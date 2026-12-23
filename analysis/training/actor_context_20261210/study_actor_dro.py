"""Compare empirical-risk and worst-actor training for the same audio-video network."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .study_actor_context import BASE_CONFIG, ROOT, SEEDS, load, predict, slice_features, teacher
from temporal_alignment_20261210.data import file_hash, load_predictions, read_json, save_predictions, write_json
from temporal_alignment_20261210.evaluate import paired_stats, score


REFERENCE = ROOT / 'runs/crema_inductive_fusion_20261210'
MODES = ('erm', 'actor_dro')
BLENDS = (.20, .40, .65, 1.)


def fit(x, rows, mode, seed, epochs, validation=None):
    torch.manual_seed(seed)
    y = x[-1]
    q = y / y.sum(1, keepdim=True)
    unanimous_max = (y == y.max(1, keepdim=True).values).sum(1) == 1
    targets = torch.where(unanimous_max[:, None], .6 * q + .4 * F.one_hot(y.argmax(1), 6), q)
    entropy = -(targets * targets.clamp_min(1e-8).log()).sum(-1)
    _, inverse = np.unique([row['group_id'] for row in rows], return_inverse=True)
    actor = torch.as_tensor(inverse, device=y.device)
    sizes = torch.bincount(actor).float()
    group_risk = torch.zeros_like(sizes)
    group_weights = torch.ones_like(sizes)
    model = teacher.Model(BASE_CONFIG).to(y.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 35, eta_min=2.5e-5)
    steps, history = 0, []
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        per_actor = torch.zeros_like(sizes)
        for ix in torch.randperm(len(y), device=y.device).split(64):
            logits = model(slice_features(x, ix))
            ce = -(targets[ix] * logits.float().log_softmax(-1)).sum(-1)
            weights = group_weights[actor[ix]]
            loss = (ce * weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss.')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            steps += 1
            with torch.no_grad():
                # KL removes the per-clip target entropy from the actor weighting statistic.
                per_actor.index_add_(0, actor[ix], ce.detach() - entropy[ix])
                decay = min(.99, (1 + steps) / (10 + steps))
                for param, average in zip(model.parameters(), ema.parameters(), strict=True):
                    average.lerp_(param, 1 - decay)
        if mode == 'actor_dro':
            # Update once per epoch so the weight sees every training actor.
            group_risk.lerp_(per_actor / sizes, .4)
            rate = (4 * (group_risk - group_risk.mean())).exp().clamp(.5, 2.)
            group_weights = rate * sizes.sum() / (rate * sizes).sum()
        scheduler.step()
        record = dict(epoch=epoch, min_actor_weight=float(group_weights.min()),
                      max_actor_weight=float(group_weights.max()))
        if validation is not None:
            p = predict(ema, validation)
            metric = score(p, validation[-1].cpu().numpy())
            record.update(metric)
            if best is None or metric['ce'] < best['ce']:
                best = dict(epoch=epoch, ce=metric['ce'], probability=p)
        history.append(record)
    print('FIT', mode, seed, history[-1], flush=True)
    return ema, best, history


def protocol():
    sources = [Path(__file__), ROOT / 'actor_context_20261210/study_actor_context.py',
               ROOT / 'av_emotion_accuracy_20261209/mobilevit_actor_cv.py', ROOT / 'manifests/crema_d.json',
               REFERENCE / 'locked.json', REFERENCE / 'validation_selected.csv']
    return {str(path.relative_to(ROOT)): file_hash(path) for path in sources}


def develop(out, epochs):
    train_rows, train = load('train')
    val_rows, val = load('val')
    base = load_predictions(REFERENCE / 'validation_selected.csv', val_rows)
    counts = val[-1].cpu().numpy()
    choices = [dict(mode='reference', blend=0., metrics=score(base, counts))]
    for mode in MODES:
        branches, rounds = [], []
        for seed in SEEDS:
            _, best, history = fit(train, train_rows, mode, seed, epochs, validation=val)
            branches.append(best['probability'])
            rounds.append(best['epoch'])
            write_json(out / f'{mode}_{seed}_history.json', history)
        branch = np.mean(branches, 0)
        for blend in BLENDS:
            candidate = (1 - blend) * base + blend * branch
            choices.append(dict(mode=mode, blend=blend, rounds=rounds, metrics=score(candidate, counts)))
    selected = max(choices, key=lambda x: (x['metrics']['correct'], -x['metrics']['ce']))
    write_json(out / 'locked.json', dict(protocol=protocol(), selected=selected, candidates=choices,
                                        seeds=SEEDS, selection='validation correct count, then vote CE'))
    print('LOCKED', selected, flush=True)


def test(out):
    lock = read_json(out / 'locked.json')
    if lock['protocol'] != protocol():
        raise ValueError('Training sources differ from the lock.')
    selected = lock['selected']
    test_rows, test_features = load('test')
    base_file = REFERENCE / 'test_selected.csv'
    base = load_predictions(base_file, test_rows)
    p = base
    if selected['mode'] != 'reference':
        train_rows, train_features = load('train')
        val_rows, val_features = load('val')
        train = [torch.cat([a, b], dim=0) for a, b in zip(train_features, val_features, strict=True)]
        del train_features, val_features
        branches = []
        for seed, rounds in zip(lock['seeds'], selected['rounds'], strict=True):
            model, _, _ = fit(train, train_rows + val_rows, selected['mode'], seed, rounds)
            branches.append(predict(model, test_features))
            torch.save(model.state_dict(), out / f'locked_seed_{seed}.pt')
        p = (1 - selected['blend']) * base + selected['blend'] * np.mean(branches, 0)
    counts = test_features[-1].cpu().numpy()
    result = dict(selected=selected, metrics=score(p, counts), base=score(base, counts),
                  paired=paired_stats(base, p, counts, [row['group_id'] for row in test_rows]),
                  reference_test_sha256=file_hash(base_file), split='reused test actors, exploratory')
    save_predictions(out / 'test_locked.csv', test_rows, p)
    write_json(out / 'test_results.json', result)
    print('TEST', result['metrics'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('develop', 'test'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Epoch count must be positive.')
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == 'develop':
        if (out / 'locked.json').exists():
            raise FileExistsError('Development is already locked.')
        develop(out, args.epochs)
    elif not (out / 'test_results.json').exists():
        test(out)


if __name__ == '__main__':
    main()
