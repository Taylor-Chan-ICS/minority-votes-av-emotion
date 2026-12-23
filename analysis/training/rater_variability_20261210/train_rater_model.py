"""Compare pooled vote supervision and a training-rater random-effects model."""

import argparse
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inductive_fusion_20261210.study import bundle, normalize, projection, slices
from marlin_transfer_20261210.study import STREAMS, file_feature, standardizers
from temporal_alignment_20261210.data import (
    CLASSES, file_hash, load_predictions, read_json, read_manifest, reference_paths, save_predictions,
    votes, write_json,
)
from temporal_alignment_20261210.evaluate import paired_stats, score
from .audit import CODES, delay_milliseconds, key, rows


MODES = ('soft_confidence', 'rater_confidence', 'soft_av', 'rater_av')
STRENGTHS = (0.25, 0.5, 1.0)
SEEDS = (13, 37, 71)
BATCH = 128


def training_ratings(responses, emotion_responses, train_rows, counts):
    """Read individual records for training clips and drop all external identifiers."""
    clip_index = {row['clip_id']: i for i, row in enumerate(train_rows)}
    distracted = set()
    for row in rows(emotion_responses):
        if row['queryType'] == '3' and row['clipName'] in clip_index:
            delay = delay_milliseconds(row['ttr'])
            if isfinite(delay) and delay > 10000:
                distracted.add(key(row))
    labels = [[] for _ in train_rows]
    raters = {}
    seen = set()
    reconstructed = np.zeros_like(counts)
    for row in rows(responses):
        if row['queryType'] != '3' or row['clipName'] not in clip_index or key(row) in distracted:
            continue
        i = clip_index[row['clipName']]
        observer = row['localid']
        if not observer or (i, observer) in seen or row['respEmo'] not in CODES:
            raise ValueError(f'Invalid individual audiovisual response on training clip {i}.')
        seen.add((i, observer))
        rater = raters.setdefault(observer, len(raters))
        label = CODES.index(row['respEmo'])
        labels[i].append((rater, label))
        reconstructed[i, label] += 1
    if not np.array_equal(reconstructed, counts):
        raise ValueError('Individual votes do not reproduce the frozen training vote counts.')
    max_votes = max(map(len, labels))
    ids = np.zeros((len(labels), max_votes), dtype=np.int64)
    choices = np.zeros_like(ids)
    observed = np.zeros_like(ids, dtype=np.bool_)
    for i, sheet in enumerate(labels):
        ids[i, :len(sheet)], choices[i, :len(sheet)] = zip(*sheet, strict=True)
        observed[i, :len(sheet)] = True
    frequency = np.bincount(ids[observed], minlength=len(raters)).astype(np.float32)
    summary = {'clips': len(labels), 'ratings': int(observed.sum()), 'raters': len(raters)}
    return tuple(map(torch.from_numpy, (ids, choices, observed, frequency / frequency.sum()))), summary


def pooled_features(samples, cache):
    result = []
    for folder, field in STREAMS:
        features = [file_feature(cache / folder / f"{row['clip_id']}.npz", field).mean(0)
                    for row in samples]
        result.append(torch.from_numpy(np.stack(features)))
    return tuple(result)


class ClipResidual(nn.Module):
    def __init__(self, mode, dims, frequencies):
        super().__init__()
        self.streams = nn.ModuleList(projection(d, 32) for d in dims if mode.endswith('_av'))
        self.head = nn.Sequential(projection(12 + 32 * len(self.streams), 64), nn.Dropout(.2), nn.Linear(64, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('frequencies', frequencies)
        self.rater_bias = nn.Parameter(torch.zeros(len(frequencies), 6)) if mode.startswith('rater_') else None

    def effects(self):
        bias = self.rater_bias - self.rater_bias.mean(dim=1, keepdim=True)
        return bias - (bias * self.frequencies[:, None]).sum(0, keepdim=True)

    def forward(self, p, features, stats):
        base = p.clamp_min(1e-12).log()
        inputs = [p, base.clamp_min(-10)]
        for i, branch in enumerate(self.streams):
            inputs.append(branch(normalize(features[i], stats[i])))
        delta = self.head(torch.cat(inputs, dim=1))
        return base, delta - delta.mean(1, keepdim=True)


def observer_ce(logits, effects, ids, choices, valid):
    logp = (logits[:, None, :] + effects[ids]).log_softmax(-1)
    nll = -logp.gather(-1, choices.unsqueeze(-1)).squeeze(-1)
    return ((nll * valid).sum(1) / valid.sum(1)).mean()


@torch.inference_mode()
def probabilities(model, base, features, stats, device, strength):
    model.eval()
    effects = None if model.rater_bias is None else model.effects()
    estimates = []
    for idx in torch.arange(len(base)).split(BATCH):
        ref, delta = model(base[idx].to(device), slices(features, idx, device), stats)
        logits = ref + strength * delta
        if effects is None:
            p = logits.softmax(-1)
        else:
            conditional = (logits[:, None, :] + strength * effects).softmax(-1)
            p = (conditional * model.frequencies[None, :, None]).sum(1)
        estimates.append(p.cpu().numpy())
    return np.concatenate(estimates)


def fit(mode, seed, epochs, train, valid, stats, ratings, device):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    p, x, q = train
    vp, vx, vcounts = valid
    ids, choices, observed, frequency = ratings
    model = ClipResidual(mode, tuple(s.shape[-1] for s in x), frequency).to(device)
    groups = [{'params': list(model.head.parameters()) + list(model.streams.parameters())}]
    if model.rater_bias is not None:
        groups.append({'params': [model.rater_bias], 'lr': .01})
    optim = torch.optim.AdamW(groups, lr=.0015, weight_decay=.02)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(p), generator=generator).split(BATCH):
            ref, delta = model(p[idx].to(device), slices(x, idx, device), stats)
            logits = ref + delta
            loss = .0125 * delta.square().mean()
            if model.rater_bias is None:
                loss = loss - (q[idx].to(device) * logits.log_softmax(-1)).sum(1).mean()
            else:
                effects = model.effects()
                batch_ratings = tuple(part[idx].to(device) for part in (ids, choices, observed))
                loss = loss + observer_ce(logits, effects, *batch_ratings) + .03 * effects.square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training objective in {mode}, epoch {epoch}.')
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
        pval = probabilities(model, vp, vx, stats, device, 0.5)
        metric = score(pval, vcounts)
        history.append(dict(epoch=epoch, **metric))
        if best is None or metric['ce'] < best['ce']:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = dict(epoch=epoch, ce=metric['ce'], state=state)
    print('FIT', mode, seed, best['epoch'], round(best['ce'], 6), flush=True)
    return best, history


def ensemble(mode, checkpoint, base, features, device, strength):
    model = ClipResidual(mode, checkpoint['dims'], checkpoint['frequencies']).to(device)
    parts = []
    for state in checkpoint['states']:
        model.load_state_dict(state)
        parts.append(probabilities(model, base, features, checkpoint['stats'], device, strength))
    return np.mean(parts, axis=0)


def source_hashes(args, reference):
    source = Path(__file__).resolve().parent.parent
    paths = (Path(__file__), source / 'rater_variability_20261210/audit.py',
             source / 'inductive_fusion_20261210/study.py', source / 'marlin_transfer_20261210/study.py',
             source / 'temporal_alignment_20261210/data.py', source / 'temporal_alignment_20261210/evaluate.py',
             args.manifest, *reference)
    return {str(p): file_hash(p) for p in paths}


def develop(args, split, reference):
    train_rows, val_rows = split['train'], split['val']
    counts = votes(train_rows)
    rater_data, summary = training_ratings(args.responses, args.emotion_responses, train_rows, counts)
    print('VERIFIED_RATINGS', summary, flush=True)
    x = pooled_features(train_rows, args.cache)
    vx = pooled_features(val_rows, args.cache)
    p = torch.from_numpy(load_predictions(reference[0], train_rows))
    vp = torch.from_numpy(load_predictions(reference[1], val_rows))
    vcounts = votes(val_rows)
    train = (p, x, torch.from_numpy(counts / counts.sum(1, keepdims=True)))
    valid = (vp, vx, vcounts)
    stats = standardizers(x)
    records = [dict(mode='reference', strength=0., metrics=score(vp.numpy(), vcounts))]
    predictions = {('reference', 0.): vp.numpy()}
    hashes = {}
    for mode in MODES:
        fits = [fit(mode, seed, args.epochs, train, valid, stats, rater_data, args.device) for seed in SEEDS]
        checkpoint = dict(dims=tuple(s.shape[-1] for s in x), stats=stats, frequencies=rater_data[-1],
                          states=[fit_result['state'] for fit_result, _ in fits])
        path = args.out / f'{mode}.pt'
        bundle(path, checkpoint)
        hashes[mode] = file_hash(path)
        write_json(args.out / f'{mode}_history.json', {str(seed): state[1] for seed, state in zip(SEEDS, fits)})
        for strength in STRENGTHS:
            pred = ensemble(mode, checkpoint, vp, vx, args.device, strength)
            predictions[(mode, strength)] = pred
            records.append(dict(mode=mode, strength=strength, metrics=score(pred, vcounts)))
    selected = max(records, key=lambda row: (row['metrics']['correct'], -row['metrics']['ce']))
    controls = {mode: max((r for r in records if r['mode'] == mode),
                          key=lambda row: (row['metrics']['correct'], -row['metrics']['ce'])) for mode in MODES}
    save_predictions(args.out / 'validation_selected.csv', val_rows,
                     predictions[(selected['mode'], selected['strength'])])
    write_json(args.out / 'locked.json',
               dict(selected=selected, controls=controls, candidates=records, weights=hashes, seeds=SEEDS,
                    epochs=args.epochs, source_sha256=source_hashes(args, reference), verified_ratings=summary,
                    raw_ratings_sha256=[file_hash(args.responses), file_hash(args.emotion_responses)],
                    selection='validation unique top-1, then full vote cross entropy',
                    inference='training rater mixture only; no held-out rater identifiers',
                    device=str(args.device), torch_version=str(torch.__version__)))
    print('LOCKED', selected, flush=True)


def test(args, test_rows, reference):
    lock = read_json(args.out / 'locked.json')
    if (lock['source_sha256'] != source_hashes(args, reference)
            or lock['device'] != str(args.device) or lock['torch_version'] != str(torch.__version__)):
        raise ValueError('Test inputs differ from the development lock.')
    path = reference_paths(args.root, 'suffix', 'test')
    base = torch.from_numpy(load_predictions(path, test_rows))
    counts = votes(test_rows)
    x = pooled_features(test_rows, args.cache)
    preds = {'reference': base.numpy()}
    for mode, choice in lock['controls'].items():
        weights = args.out / f'{mode}.pt'
        if file_hash(weights) != lock['weights'][mode]:
            raise ValueError(f'Checkpoint changed in mode {mode}.')
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        preds[mode] = ensemble(mode, checkpoint, base, x, args.device, choice['strength'])
    selected = preds[lock['selected']['mode']]
    save_predictions(args.out / 'test_locked.csv', test_rows, selected)
    result = dict(selected=score(selected, counts), base=score(base.numpy(), counts),
                  choice=lock['selected'], test_reference_sha256=file_hash(path),
                  controls={mode: score(pred, counts) for mode, pred in preds.items() if mode != 'reference'},
                  paired=paired_stats(base.numpy(), selected, counts, [r['group_id'] for r in test_rows]),
                  split='historical test, exploratory')
    write_json(args.out / 'test_results.json', result)
    print('TEST', result['selected'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('develop', 'test'))
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--manifest', type=Path, default=Path('manifests/crema_d.json'))
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--responses', type=Path)
    parser.add_argument('--emotion-responses', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1 or args.phase == 'develop' and not (args.responses and args.emotion_responses):
        parser.error('Positive epochs and both individual rating tables are required for development.')
    args.root = args.root.resolve()
    for name in ('manifest', 'cache', 'responses', 'emotion_responses', 'out'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, args.root / value)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    split = read_manifest(args.manifest)
    reference = reference_paths(args.root, 'suffix', 'develop')
    if args.phase == 'develop':
        if (args.out / 'locked.json').exists():
            raise FileExistsError('Choose a new output directory for development.')
        develop(args, split, reference)
    elif not (args.out / 'test_results.json').exists():
        test(args, split['test'], reference)


if __name__ == '__main__':
    main()
