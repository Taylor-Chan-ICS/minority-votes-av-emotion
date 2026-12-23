"""Compare frozen face-video features with the current frame-based representation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inductive_fusion_20261210.study import apply_delta, bundle, normalize, projection
from temporal_alignment_20261210.data import (
    file_hash, load_predictions, read_json, read_manifest, reference_paths, save_predictions, votes, write_json,
)
from temporal_alignment_20261210.evaluate import paired_stats, score


STREAMS = (
    ('crema_beit_emotion_large', 'visual_seq'),
    ('crema_hubert_superb', 'audio_seq'),
    ('crema_odyssey_categorical', 'audio_seq'),
)
MODES = ('frame_control', 'marlin_level', 'marlin_motion')
STRENGTHS = (0.25, 0.5, 1.0)
SEEDS = (13, 37, 71)
BATCH = 128


def file_feature(path, field):
    with np.load(path, allow_pickle=False) as source:
        value = source[field].astype(np.float32)
    if value.ndim != 2 or value.shape[0] != 8 or not np.isfinite(value).all():
        raise ValueError(f'Invalid eight-window features: {path}')
    return value


def features(rows, cache, marlin):
    groups = [[] for _ in range(1 + len(STREAMS))]
    for row in rows:
        name = f"{row['clip_id']}.npz"
        for group, (folder, field) in zip(groups, STREAMS):
            group.append(file_feature(cache / folder / name, field).mean(0))
        groups[-1].append(file_feature(marlin / name, 'visual_seq'))
    return tuple(torch.from_numpy(np.stack(group)) for group in groups)


def standardizers(x):
    pairs = []
    for value in x:
        flat = value.reshape(-1, value.shape[-1])
        sd = flat.std(0, unbiased=False)
        pairs.append((flat.mean(0), sd.clamp_min(max(1e-4, float(sd.median()) * .05))))
    return pairs


class Fusion(nn.Module):
    def __init__(self, mode, dims):
        super().__init__()
        self.mode = mode
        self.stream = nn.ModuleList(projection(d, 48) for d in dims[:-1])
        width = 12 + 48 * len(self.stream)
        if mode != 'frame_control':
            self.face_video = projection(dims[-1], 48)
            width += 48
        if mode == 'marlin_motion':
            self.motion = projection(dims[-1], 48)
            self.attention = nn.Linear(48, 1)
            width += 48
        self.head = nn.Sequential(projection(width, 96), nn.Dropout(.25), nn.Linear(96, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, p, data, stats):
        log = p.clamp_min(1e-12).log()
        inputs = [p, log.clamp_min(-10)]
        inputs.extend(module(normalize(value, stat))
                      for module, value, stat in zip(self.stream, data[:-1], stats[:-1], strict=True))
        if self.mode != 'frame_control':
            face = normalize(data[-1], stats[-1])
            inputs.append(self.face_video(face).mean(1))
        if self.mode == 'marlin_motion':
            changes = self.motion(torch.diff(face, dim=1))
            weights = self.attention(changes).softmax(1)
            inputs.append((weights * changes).sum(1))
        delta = self.head(torch.cat(inputs, dim=1))
        return log, delta - delta.mean(dim=1, keepdim=True)


def subset(matrices, index, device):
    return tuple(x[index].to(device) for x in matrices)


@torch.inference_mode()
def infer(model, base, data, stats, device):
    model.eval()
    out = []
    for index in torch.arange(len(base)).split(BATCH):
        _, delta = model(base[index].to(device), subset(data, index, device), stats)
        out.append(delta.cpu())
    return torch.cat(out)


def fit(args, mode, seed, train, val, stats, dims):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = Fusion(mode, dims).to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    base, data, counts = train
    val_base, val_data, val_counts = val
    c = torch.from_numpy(counts)
    q = c / c.sum(1, keepdim=True)
    eligible = (c == c.max(dim=1, keepdim=True).values).sum(1, keepdim=True) == 1
    target = torch.where(eligible, .7 * q + .3 * F.one_hot(c.argmax(1), 6), q)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in torch.randperm(len(base), generator=rng).split(BATCH):
            log, delta = model(base[index].to(args.device), subset(data, index, args.device), stats)
            ce = -(target[index].to(args.device) * (log + delta).log_softmax(1)).sum(1).mean()
            loss = ce + .015 * delta.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
        delta = infer(model, val_base, val_data, stats, args.device)
        metric = score(apply_delta(val_base, delta, .5), val_counts)
        history.append(metric)
        if best is None or metric['ce'] < best['ce']:
            best = {'epoch': epoch, 'ce': metric['ce'], 'delta': delta,
                    'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    print('FIT', mode, seed, best['epoch'], round(best['ce'], 6), flush=True)
    return best, history


def audit_assets(args, sources):
    data_root = Path(__file__).resolve().parent.parent
    code = (Path(__file__), data_root / 'inductive_fusion_20261210/study.py',
            data_root / 'temporal_alignment_20261210/evaluate.py', data_root / 'temporal_alignment_20261210/data.py')
    return {'source_sha256': [file_hash(p) for p in sources],
            'manifest_sha256': file_hash(args.root / 'manifests/crema_d.json'),
            'marlin_extractor_sha256': file_hash(args.marlin / 'extractor.json'),
            'code_sha256': [file_hash(p) for p in code]}


def develop(args, split, sources, assets):
    train_rows, val_rows = split['train'], split['val']
    print('Loading train and validation features', flush=True)
    train = (torch.from_numpy(load_predictions(sources[0], train_rows)),
             features(train_rows, args.cache, args.marlin), votes(train_rows))
    val = (torch.from_numpy(load_predictions(sources[1], val_rows)),
           features(val_rows, args.cache, args.marlin), votes(val_rows))
    stats = standardizers(train[1])
    dims = tuple(x.shape[-1] for x in train[1])
    candidates = [{'mode': 'reference', 'strength': 0.0, 'metrics': score(val[0].numpy(), val[2])}]
    saved = {}
    for mode in MODES:
        trained = [fit(args, mode, seed, train, val, stats, dims) for seed in SEEDS]
        delta = torch.stack([item[0]['delta'] for item in trained]).mean(0)
        path = args.out / f'{mode}.pt'
        bundle(path, {'states': [item[0]['state'] for item in trained], 'dims': dims, 'stats': stats})
        saved[mode] = file_hash(path)
        write_json(args.out / f'{mode}_history.json', dict(zip(map(str, SEEDS), [item[1] for item in trained])))
        for strength in STRENGTHS:
            p = apply_delta(val[0], delta, strength)
            candidates.append({'mode': mode, 'strength': strength, 'metrics': score(p, val[2])})
            save_predictions(args.out / f'val_{mode}_{strength}.csv', val_rows, p)
    winner = max(candidates, key=lambda row: (row['metrics']['correct'], -row['metrics']['ce']))
    write_json(args.out / 'development_results.json', {'candidates': candidates, 'selected': winner})
    write_json(args.out / 'locked.json', {'selected': winner, 'hashes': assets, 'weights': saved,
               'seeds': SEEDS, 'epochs': args.epochs, 'selection': 'validation unique top-1, then vote CE',
               'comparison': 'BEiT residual with frozen teacher OOF on train and adapted outputs on val/test'})
    print('LOCKED', winner, flush=True)


def test(args, split, assets):
    lock = read_json(args.out / 'locked.json')
    if lock['hashes'] != assets:
        raise ValueError('The locked benchmark assets changed.')
    selected = lock['selected']
    rows = split['test']
    counts = votes(rows)
    reference = reference_paths(args.root, 'suffix', 'test')
    base = torch.from_numpy(load_predictions(reference, rows))
    if selected['mode'] == 'reference':
        p = base.numpy()
    else:
        mode = selected['mode']
        path = args.out / f'{mode}.pt'
        if file_hash(path) != lock['weights'][mode]:
            raise ValueError('Locked weights have changed.')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        data = features(rows, args.cache, args.marlin)
        model = Fusion(mode, checkpoint['dims']).to(args.device)
        deltas = []
        for state in checkpoint['states']:
            model.load_state_dict(state)
            deltas.append(infer(model, base, data, checkpoint['stats'], args.device))
        p = apply_delta(base, torch.stack(deltas).mean(0), selected['strength'])
    result = {'selected': score(p, counts), 'base': score(base.numpy(), counts), 'validation': selected,
              'paired': paired_stats(base.numpy(), p, counts, [r['group_id'] for r in rows]),
              'test_reference_sha256': file_hash(reference), 'split': 'reused historical test, exploratory'}
    save_predictions(args.out / 'test_locked.csv', rows, p)
    write_json(args.out / 'test_results.json', result)
    print('TEST', result['selected'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('develop', 'test'))
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--marlin', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Epoch count must be positive.')
    args.root = args.root.resolve()
    for name in ('cache', 'marlin', 'out'):
        setattr(args, name, args.root / getattr(args, name))
    lock = args.out / 'locked.json'
    if args.phase == 'develop' and lock.exists():
        raise FileExistsError(f'Development is already locked: {lock}')
    if args.phase == 'test' and (args.out / 'test_results.json').exists():
        print('Test already scored.', flush=True)
        return
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    splits = read_manifest(args.root / 'manifests/crema_d.json')
    sources = reference_paths(args.root, 'suffix', 'develop')
    assets = audit_assets(args, sources)
    if args.phase == 'develop':
        develop(args, splits, sources, assets)
    else:
        test(args, splits, assets)


if __name__ == '__main__':
    main()
