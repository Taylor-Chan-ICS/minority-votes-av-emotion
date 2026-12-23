"""Test same-actor modality swaps with supervised, matched augmentation controls."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from inductive_fusion_20261210.study import bundle
from marlin_transfer_20261210.study import Fusion, file_feature, standardizers, subset
from rater_variability_20261210.evaluate_minority import minority_values, summarize, vote_calibration
from temporal_alignment_20261210.data import (
    file_hash, load_predictions, read_json, read_manifest, save_predictions, votes, write_json,
)
from temporal_alignment_20261210.evaluate import paired_stats, score
from .study_matched_pairs import matched_blocks


MODES = ('joint_only', 'unimodal_no_swap', 'cross_actor_swap', 'within_actor_swap')
SEEDS = (13, 37, 71)
BLENDS = (.25, .5, 1.)
BATCH_SIZE = 128
BLOCKS_PER_UPDATE = 8
AUXILIARY_WEIGHT = .25
REAL_ONLY_EPOCHS = 2
DEFAULT_TABLE = Path('CREMA-D数据集/tabulatedVotes.csv')
DEFAULT_S2D = Path('cache/crema_s2d_dfew_20261210')
DEFAULT_REFERENCE = Path('runs/crema_s2d_dfew_20261210')
# Streams 0 and 3 are visual. Streams 1 and 2 encode only the original audio.
STREAMS = (('crema_beit_emotion_large', 'visual_seq'), ('crema_hubert_superb', 'audio_seq'),
           ('crema_odyssey_categorical', 'audio_seq'))


def unimodal_votes(path, rows):
    """Read the official audio-only and video-only supervision for training clips."""
    index = {row['clip_id']: i for i, row in enumerate(rows)}
    tables = np.full((2, len(rows), 6), -1, dtype=np.float32)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for vote in csv.DictReader(handle):
            ident = vote['fileName']
            modality = int(vote['']) // 100_000
            if ident not in index or modality not in (1, 2):
                continue
            entry = tables[modality - 1, index[ident]]
            count = np.asarray([int(vote[key]) for key in 'ADFHNS'], dtype=np.float32)
            if (entry[0] >= 0 or (count < 0).any() or count.sum() <= 0
                    or count.sum() != int(vote['numResponses'])):
                raise ValueError(f'Invalid modality vote vector for {ident}, type {modality}.')
            entry[:] = count / count.sum()
    if (tables < 0).any():
        raise ValueError('The official table lacks single-modality votes for training clips.')
    return tuple(torch.from_numpy(table) for table in tables)


def features(rows, cache, s2d):
    groups = [[] for _ in range(len(STREAMS) + 1)]
    for row in rows:
        name = f"{row['clip_id']}.npz"
        for group, (folder, key) in zip(groups[:-1], STREAMS, strict=True):
            group.append(file_feature(cache / folder / name, key).mean(0))
        groups[-1].append(file_feature(s2d / name, 'visual_seq'))
    return tuple(torch.from_numpy(np.stack(group)) for group in groups)


def mixed_inputs(data, acoustic, visual, device):
    return tuple(source[acoustic if i in (1, 2) else visual].to(device)
                 for i, source in enumerate(data))


def pair_indices(blocks, mode):
    """Both swap arms expose exactly the same four clips in each modality."""
    if mode in ('joint_only', 'unimodal_no_swap'):
        return blocks.flatten(), blocks.flatten()
    permutation = (1, 0, 3, 2) if mode == 'within_actor_swap' else (3, 2, 1, 0)
    return blocks.flatten(), blocks[:, permutation].flatten()


def logits(model, inputs, stats):
    # A uniform offset excludes the unavailable joint-teacher prediction for each synthetic clip.
    base = inputs[0].new_full((len(inputs[0]), 6), 1 / 6)
    return model(base, inputs, stats)[1]


@torch.inference_mode()
def predict(model, data, stats, device):
    model.eval()
    return torch.cat([logits(model, subset(data, batch, device), stats).softmax(1).cpu()
                      for batch in torch.arange(len(data[0])).split(BATCH_SIZE)]).numpy()


def measure(probabilities, rows):
    counts = votes(rows)
    minor, coverage = minority_values(probabilities, counts)
    return {'full': score(probabilities, counts), 'coverage': coverage,
            'minority': {name: summarize(values) for name, values in minor.items()},
            'calibration': vote_calibration(probabilities, counts)}


def fit(args, mode, seed, train, valid, stats, single_votes, blocks):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    data, train_rows = train
    val_data, val_rows = valid
    counts = torch.from_numpy(votes(train_rows))
    joint = counts / counts.sum(1, keepdim=True)
    unique = (counts == counts.amax(1, keepdim=True)).sum(1, keepdim=True) == 1
    joint = torch.where(unique, .7 * joint + .3 * F.one_hot(counts.argmax(1), 6), joint)
    audio_votes, face_votes = single_votes
    dims = tuple(stream.shape[-1] for stream in data)
    model = Fusion('marlin_level', dims).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
    history = []
    warmup_epochs = args.epochs - REAL_ONLY_EPOCHS
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = torch.zeros(2, device=args.device)
        batches = torch.randperm(len(counts), generator=rng).split(BATCH_SIZE)
        for batch in batches:
            source = subset(data, batch, args.device)
            targets = joint[batch].to(args.device)
            if epoch <= warmup_epochs:
                draw = torch.randint(len(blocks), (BLOCKS_PER_UPDATE,), generator=rng)
                acoustic, visual = pair_indices(blocks[draw], mode)
                extra = mixed_inputs(data, acoustic, visual, args.device)
                source = tuple(torch.cat((original, added)) for original, added in zip(source, extra, strict=True))
                aux_targets = (joint[acoustic] if mode == 'joint_only'
                               else .5 * (audio_votes[acoustic] + face_votes[visual]))
                targets = torch.cat((targets, aux_targets.to(args.device)))
            losses = -(targets * logits(model, source, stats).log_softmax(1)).sum(1)
            original_ce = losses[:len(batch)].mean()
            aux_ce = losses[len(batch):].mean() if epoch <= warmup_epochs else original_ce.new_zeros(())
            loss = original_ce + AUXILIARY_WEIGHT * aux_ce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((original_ce.detach(), aux_ce.detach()))
        scheduler.step()
        probability = predict(model, val_data, stats, args.device)
        main_loss, auxiliary_loss = (totals / len(batches)).cpu().tolist()
        history.append(dict(epoch=epoch, real_ce=main_loss, auxiliary_ce=auxiliary_loss,
                            validation=score(probability, votes(val_rows))))
    print('FIT', mode, seed, history[-1]['validation'], flush=True)
    return model.state_dict(), probability, history


def reference_paths(args):
    lock = read_json(args.reference / 'locked.json')
    choice = lock['selected']
    return (args.reference / 'locked.json',
            args.reference / f"val_{choice['mode']}_{choice['strength']}.csv",
            args.reference / 'test_locked.csv')


def asset_hashes(args, manifest, ref):
    root = Path(__file__).resolve().parent.parent
    paths = (Path(__file__), manifest, *ref[:2], args.s2d / 'extractor.json',
             root / 'actor_context_20261210/study_matched_pairs.py',
             root / 'marlin_transfer_20261210/study.py', root / 'inductive_fusion_20261210/study.py',
             root / 'temporal_alignment_20261210/data.py', root / 'temporal_alignment_20261210/evaluate.py',
             root / 'rater_variability_20261210/evaluate_minority.py')
    return {str(path): file_hash(path) for path in paths}


def develop(args, split, refs, assets):
    train_rows, val_rows = split['train'], split['val']
    train = (features(train_rows, args.cache, args.s2d), train_rows)
    valid = (features(val_rows, args.cache, args.s2d), val_rows)
    stats = standardizers(train[0])
    single_votes = unimodal_votes(args.vote_table, train_rows)
    pool = {seed: matched_blocks(train_rows, votes(train_rows), seed) for seed in SEEDS}
    blocks = {seed: torch.from_numpy(values[0]) for seed, values in pool.items()}
    reference = load_predictions(refs[1], val_rows)
    candidates = [{'mode': 'reference', 'blend': 0., 'metrics': score(reference, votes(val_rows))}]
    controls, hashes = {}, {}
    rank = lambda x: (x['metrics']['correct'], -x['metrics']['ce'])
    for mode in MODES:
        runs = [fit(args, mode, seed, train, valid, stats, single_votes, blocks[seed]) for seed in SEEDS]
        ensemble = np.mean([run[1] for run in runs], axis=0)
        path = args.out / f'{mode}.pt'
        bundle(path, dict(states=[run[0] for run in runs], stats=stats,
                          dims=tuple(stream.shape[-1] for stream in train[0])))
        hashes[mode] = file_hash(path)
        write_json(args.out / f'{mode}_histories.json', dict(zip(map(str, SEEDS), [run[2] for run in runs])))
        arms = []
        for blend in BLENDS:
            p = (1 - blend) * reference + blend * ensemble
            record = dict(mode=mode, blend=blend, metrics=score(p, votes(val_rows)))
            arms.append(record)
        candidates.extend(arms)
        controls[mode] = max(arms, key=rank)
    selected = max(candidates, key=rank)
    # Evaluate the matched training interventions using the same terminal blend.
    matched_blend = selected['blend'] or .5
    write_json(args.out / 'locked.json', dict(selected=selected, candidates=candidates, controls=controls,
               matched_blend=matched_blend, checkpoint_hashes=hashes, assets=assets, seeds=SEEDS,
               train_vote_table_sha256=file_hash(args.vote_table), training_pool={str(k): v[1] for k, v in pool.items()},
               epochs=args.epochs, real_only_tail=REAL_ONLY_EPOCHS, training_loss_weight=AUXILIARY_WEIGHT,
               split='validation actors locked; comparison uses the historical exploratory test'))
    print('LOCKED', selected, flush=True)


def test(args, rows, refs, assets):
    lock = read_json(args.out / 'locked.json')
    if assets != lock['assets']:
        raise ValueError('Input fingerprints changed after development.')
    reference = load_predictions(refs[2], rows)
    data = features(rows, args.cache, args.s2d)
    report = {'reference': measure(reference, rows)}
    selected = lock['selected']
    final = reference
    for mode in MODES:
        path = args.out / f'{mode}.pt'
        if file_hash(path) != lock['checkpoint_hashes'][mode]:
            raise ValueError(f'Weights changed after development for {mode}.')
        ckpt = torch.load(path, weights_only=True, map_location='cpu')
        model = Fusion('marlin_level', ckpt['dims']).to(args.device)
        parts = []
        for weights in ckpt['states']:
            model.load_state_dict(weights)
            parts.append(predict(model, data, ckpt['stats'], args.device))
        ensemble = np.mean(parts, axis=0)
        blend = lock['matched_blend']
        p = (1 - blend) * reference + blend * ensemble
        save_predictions(args.out / f'test_{mode}.csv', rows, p)
        report[mode] = measure(p, rows)
        if selected['mode'] == mode:
            final = p
    save_predictions(args.out / 'test_locked.csv', rows, final)
    counts = votes(rows)
    actors = [row['group_id'] for row in rows]
    write_json(args.out / 'test_results.json', dict(selected=selected, test=measure(final, rows), controls=report,
               paired=paired_stats(reference, final, counts, actors), test_reference_sha256=file_hash(refs[2]),
               historical_test=True))
    print('TEST', {key: value['full']['correct'] for key, value in report.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('develop', 'test'))
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--manifest', type=Path, default=Path('manifests/crema_d.json'))
    parser.add_argument('--vote-table', type=Path, default=DEFAULT_TABLE)
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--s2d', type=Path, default=DEFAULT_S2D)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    args = parser.parse_args()
    if args.epochs <= REAL_ONLY_EPOCHS:
        parser.error('Training requires at least one augmentation epoch before the real-only tail.')
    root = args.root.resolve()
    for field in ('manifest', 'vote_table', 'cache', 's2d', 'reference', 'out'):
        setattr(args, field, root / getattr(args, field))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == 'develop' and (args.out / 'locked.json').exists():
        raise FileExistsError('Development is already locked.')
    if args.phase == 'test' and (args.out / 'test_results.json').exists():
        print('Historical test already scored.', flush=True)
        return
    torch.set_num_threads(2)
    split = read_manifest(args.manifest)
    refs = reference_paths(args)
    assets = asset_hashes(args, args.manifest, refs)
    if args.phase == 'develop':
        develop(args, split, refs, assets)
    else:
        test(args, split['test'], refs, assets)


if __name__ == '__main__':
    main()
