"""Matched ranking supervision using two actors reading the same sentence."""

import argparse
from collections import defaultdict
import copy
import heapq
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from temporal_alignment_20261210.data import (
    file_hash, load_predictions, read_json, read_manifest, save_predictions, votes, write_json,
)
from temporal_alignment_20261210.evaluate import paired_stats, score


MODES = ('ce', 'random_pairs', 'within_actor')
SEEDS = (13, 37, 71)
BLENDS = (.2, .4, .65, 1.)
REFERENCE = Path('runs/crema_inductive_fusion_20261210')
PAIR_WEIGHT = .20
BATCH_CLIPS = 64
BLOCKS_PER_STEP = 4
MINIMUM_VOTE_GAP = 3


def sentence(row):
    # Actor identity is read separately. The emotion and intensity codes never enter pairing.
    fields = row['clip_id'].split('_', maxsplit=2)
    if len(fields) != 3 or not fields[1]:
        raise ValueError(f"Expected a CREMA-D clip with a sentence code: {row['clip_id']}")
    return fields[1]


def matched_blocks(rows, counts, seed):
    """Find 2x2 actor-by-category groups with strictly matched clip exposure."""
    rng = np.random.default_rng(seed)
    actor_sentence = defaultdict(lambda: defaultdict(list))
    labels = np.asarray(counts).argmax(axis=1)
    sorted_counts = np.sort(counts, axis=1)
    eligible = sorted_counts[:, -1] - sorted_counts[:, -2] >= MINIMUM_VOTE_GAP
    for i, row in enumerate(rows):
        if eligible[i]:
            actor_sentence[(str(row['group_id']), sentence(row))][int(labels[i])].append(i)
    strata = defaultdict(dict)
    for (actor, text), classes in sorted(actor_sentence.items()):
        for c1, c2 in combinations(sorted(classes), 2):
            pairs = [(a, b) for a in classes[c1] for b in classes[c2]]
            rng.shuffle(pairs)
            strata[(text, c1, c2)][actor] = pairs
    result, class_pair_counts = [], defaultdict(int)
    for (_, c1, c2), by_actor in sorted(strata.items()):
        queue = [(-len(pairs), rng.random(), actor) for actor, pairs in by_actor.items()]
        heapq.heapify(queue)
        while len(queue) >= 2:
            first, second = heapq.heappop(queue), heapq.heappop(queue)
            clips = [*by_actor[first[2]].pop(), *by_actor[second[2]].pop()]
            result.append(clips)
            class_pair_counts[f'{c1}-{c2}'] += 1
            for neg, _, actor in (first, second):
                if neg < -1:
                    heapq.heappush(queue, (neg + 1, rng.random(), actor))
    if not result:
        raise ValueError('No two training actors support the same sentence and vote-class pair.')
    blocks = np.asarray(result, dtype=np.int64)
    info = {'blocks': len(blocks), 'distinct_clips': int(np.unique(blocks).size),
            'eligible_clips': int(eligible.sum()), 'class_pair_counts': dict(class_pair_counts)}
    return blocks, info


def ranking_loss(logits, labels, mode):
    """Use the same four outputs for within-actor and shuffled pair directions."""
    classes = labels[:, :2]
    contrast = (logits.gather(2, classes[:, 0, None, None].expand(-1, 4, 1))
                - logits.gather(2, classes[:, 1, None, None].expand(-1, 4, 1))).squeeze(2)
    left, right = contrast[:, ::2], contrast[:, 1::2]
    if mode == 'random_pairs':
        right = right.flip(dims=(1,))
    return F.softplus(-0.5 * (left - right)).mean()


def fit(runtime, rows, data, val, mode, seed, epochs):
    torch.manual_seed(seed)
    counts = data[-1]
    counts_np = counts.cpu().numpy()
    anchors = counts.argmax(1)
    q = counts / counts.sum(1, keepdim=True)
    unique = (counts == counts.max(1, keepdim=True).values).sum(1) == 1
    target = torch.where(unique[:, None], .6 * q + .4 * F.one_hot(anchors, 6), q)
    blocks, summary = matched_blocks(rows, counts_np, seed)
    blocks = torch.as_tensor(blocks, device=counts.device)
    rng = torch.Generator(device=counts.device).manual_seed(seed + 2037)
    model = runtime.teacher.Model(runtime.BASE_CONFIG).to(counts.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 35, eta_min=2.5e-5)
    val_counts = None if val is None else val[-1].cpu().numpy()
    steps, history, predictions = 0, [], []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sums = []
        for index in torch.randperm(len(counts), generator=rng, device=counts.device).split(BATCH_CLIPS):
            draw = torch.randint(len(blocks), (BLOCKS_PER_STEP,), generator=rng, device=counts.device)
            paired = blocks[draw]
            batch = torch.cat((index, paired.flatten()))
            logits = model(runtime.slice_features(data, batch)).float()
            ce = -(target[batch] * logits.log_softmax(1)).sum(1).mean()
            rank = ranking_loss(logits[len(index):].reshape(-1, 4, 6), anchors[paired], mode)
            loss = ce if mode == 'ce' else ce + PAIR_WEIGHT * rank
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{mode} produced a non-finite loss in epoch {epoch}.')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            decay = min(.99, (1 + steps) / (10 + steps))
            with torch.no_grad():
                for previous, current in zip(ema.parameters(), model.parameters(), strict=True):
                    previous.lerp_(current, 1 - decay)
            loss_sums.append(torch.stack((ce.detach(), rank.detach())))
        schedule.step()
        ce, rank = torch.stack(loss_sums).mean(0).tolist()
        entry = dict(epoch=epoch, train_ce=ce, pair_loss=rank)
        if val is not None:
            p = runtime.predict(ema, val)
            predictions.append(p)
            entry.update(score(p, val_counts))
        history.append(entry)
    print('FIT', mode, seed, history[-1], summary, flush=True)
    return ema, predictions, history, summary


def ordering(row):
    return row['metrics']['correct'], -row['metrics']['ce']


def verify_rows(rows, values, expected):
    by_id = {row['clip_id']: row for row in expected}
    if len(rows) != len(by_id) or len(rows) != len({row['clip_id'] for row in rows}):
        raise ValueError('Loaded rows differ from the frozen split.')
    if any(str(by_id[row['clip_id']]['group_id']) != str(row['group_id']) for row in rows):
        raise ValueError('Loaded actor assignments differ from the frozen split.')
    if not np.array_equal(votes([by_id[row['clip_id']] for row in rows]), values[-1].cpu().numpy()):
        raise ValueError('Loaded votes differ from the frozen split.')


def develop(runtime, out, split, hashes, epochs):
    rows, data = runtime.load('train')
    val_rows, val = runtime.load('val')
    verify_rows(rows, data, split['train'])
    verify_rows(val_rows, val, split['val'])
    val_counts = val[-1].cpu().numpy()
    ref = load_predictions(runtime.ROOT / REFERENCE / 'validation_selected.csv', val_rows)
    metrics = [dict(mode='reference', blend=0., metrics=score(ref, val_counts))]
    best_by_mode, ensembles, pool = {}, {}, {}
    for mode in MODES:
        parts = []
        for seed in SEEDS:
            _, p, history, summary = fit(runtime, rows, data, val, mode, seed, epochs)
            parts.append(p)
            write_json(out / f'{mode}_{seed}_history.json', history)
            if seed in pool and pool[seed] != summary:
                raise ValueError('Pair pool differs across treatment arms.')
            pool[seed] = summary
        ensemble = np.mean(parts, axis=0)
        ensembles[mode] = ensemble
        standalone = [score(p, val_counts) for p in ensemble]
        best_accuracy = max(range(epochs), key=lambda i: (standalone[i]['correct'], -standalone[i]['ce']))
        best_ce = min(range(epochs), key=lambda i: standalone[i]['ce'])
        choices = []
        for epoch in sorted({best_accuracy, best_ce}):
            for blend in BLENDS:
                p = (1 - blend) * ref + blend * ensemble[epoch]
                choices.append(dict(mode=mode, epoch=epoch+1, blend=blend, metrics=score(p, val_counts)))
        best_by_mode[mode] = best = max(choices, key=ordering)
        metrics.extend(choices)
        print('VALIDATION', best, flush=True)
    winner = max(metrics, key=ordering)
    comparison = best_by_mode['ce'] if winner['mode'] == 'reference' else winner
    epoch, blend = comparison['epoch'], comparison['blend']
    controls = {}
    for mode, ensemble in ensembles.items():
        p = (1 - blend) * ref + blend * ensemble[epoch-1]
        controls[mode] = dict(mode=mode, epoch=epoch, blend=blend, metrics=score(p, val_counts))
        save_predictions(out / f'validation_{mode}.csv', val_rows, p)
    write_json(out / 'locked.json',
               dict(winner=winner, controls=controls, best_by_mode=best_by_mode, candidates=metrics, assets=hashes,
                    seeds=SEEDS, epochs=epochs, training_pair_pools=pool, margin=MINIMUM_VOTE_GAP,
                    pair_weight=PAIR_WEIGHT, selection='validation unique AV top-1, then vote CE',
                    control='CE and rank arms see the same minibatches, refit length, and blend; rank pairs differ only by swapping the two right endpoints'))
    print('LOCKED', winner, flush=True)


def test(runtime, out, split, hashes):
    lock = read_json(out / 'locked.json')
    if hashes != lock['assets']:
        raise ValueError('Frozen sources changed after development.')
    winner = lock['winner']
    rows, x = runtime.load('train')
    val_rows, v = runtime.load('val')
    verify_rows(rows, x, split['train'])
    verify_rows(val_rows, v, split['val'])
    train = [torch.cat((a, b), dim=0) for a, b in zip(x, v, strict=True)]
    del x, v
    checkpoints = {}
    for mode, recipe in lock['controls'].items():
        checkpoints[mode] = []
        for seed in lock['seeds']:
            path = out / f'refit_{mode}_{seed}.pt'
            metadata = dict(mode=mode, seed=seed, epoch=recipe['epoch'], lock=file_hash(out / 'locked.json'))
            if path.exists():
                saved = torch.load(path, weights_only=True, map_location='cpu')
                if saved['metadata'] != metadata:
                    raise ValueError(f'Refit checkpoint mismatches the lock: {path}.')
            else:
                model, _, _, _ = fit(runtime, rows+val_rows, train, None, mode, seed, recipe['epoch'])
                stage = path.with_suffix('.pt.tmp')
                torch.save(dict(state=model.state_dict(), metadata=metadata), stage)
                stage.replace(path)
                del model
            checkpoints[mode].append(path)
    del train
    torch.cuda.empty_cache()
    test_rows, data = runtime.load('test')
    verify_rows(test_rows, data, split['test'])
    counts = data[-1].cpu().numpy()
    ref_path = runtime.ROOT / REFERENCE / 'test_selected.csv'
    ref = load_predictions(ref_path, test_rows)
    predictions = {'reference': ref}
    model = runtime.teacher.Model(runtime.BASE_CONFIG).to(data[-1].device)
    for mode, choice in lock['controls'].items():
        parts = []
        for path in checkpoints[mode]:
            state = torch.load(path, weights_only=True, map_location='cpu')['state']
            model.load_state_dict(state)
            parts.append(runtime.predict(model, data))
        p = (1 - choice['blend']) * ref + choice['blend'] * np.mean(parts, axis=0)
        predictions[mode] = p
        save_predictions(out / f'test_{mode}.csv', test_rows, p)
    selected = predictions[winner['mode']]
    save_predictions(out / 'test_locked.csv', test_rows, selected)
    result = dict(metrics=score(selected, counts), choice=winner,
                  controls={k: score(p, counts) for k, p in predictions.items()},
                  paired=paired_stats(ref, selected, counts, [r['group_id'] for r in test_rows]),
                  test_reference_sha256=file_hash(ref_path), split='historical test, exploratory')
    write_json(out / 'test_results.json', result)
    print('TEST', result['metrics'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('develop', 'test'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=9)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Epoch count must be positive.')
    from . import study_actor_context as runtime

    root = runtime.ROOT
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = root / 'manifests/crema_d.json'
    paths = (Path(__file__), manifest, root / REFERENCE / 'validation_selected.csv',
             root / 'actor_context_20261210/study_actor_context.py',
             root / 'av_emotion_accuracy_20261209/mobilevit_actor_cv.py',
             root / 'av_emotion_accuracy_20261209/external_audio_actor_cv.py')
    hashes = {str(path): file_hash(path) for path in paths}
    split = read_manifest(manifest)
    if args.phase == 'develop':
        if (out / 'locked.json').exists():
            raise FileExistsError('Choose a new output directory for development.')
        develop(runtime, out, split, hashes, args.epochs)
    elif not (out / 'test_results.json').exists():
        test(runtime, out, split, hashes)


if __name__ == '__main__':
    main()
