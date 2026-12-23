"""Compare the six original supervision controls with real CREMA-D audience votes."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from av_emotion.model import vote_targets
from inductive_fusion_20261210.study import apply_delta, bundle, predict, slices
from marlin_transfer_20261210.study import standardizers
from temporal_alignment_20261210.data import (
    CLASSES, file_hash, load_predictions, read_json, read_manifest, reference_paths, save_predictions,
    votes, write_json,
)
from temporal_alignment_20261210.evaluate import paired_stats, score
from .evaluate_minority import minority_values, paired_comparisons, summarize, vote_calibration
from .train_rater_model import BATCH, SEEDS, STREAMS, ClipResidual, pooled_features


MODES = ('hard', 'uniform', 'prior', 'matched', 'matched_prior', 'shuffle', 'real')
REGULARIZATION = .0125
BOOTSTRAP_DRAWS = 3000


def reference(args, rows, path=None):
    if args.reference == 'uniform':
        return torch.full((len(rows), len(CLASSES)), 1 / len(CLASSES))
    return torch.from_numpy(load_predictions(path, rows))


def build_targets(counts, condition, seed):
    targets, _, _, diagnostics = vote_targets(counts, condition, epsilon=.1, shrinkage=2.,
                                              fixed_weight=.5, swap_seed=seed)
    return torch.from_numpy(targets), diagnostics


def fit(args, condition, seed, train, validation, stats):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    base, features, counts = train
    val_base, val_features, val_counts = validation
    target, diagnostics = build_targets(counts, condition, seed)
    dims = tuple(feature.shape[-1] for feature in features)
    model = ClipResidual('soft_av', dims, torch.ones(1)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.02)
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(base), generator=generator).split(BATCH):
            log, delta = model(base[idx].to(args.device), slices(features, idx, args.device), stats)
            loss = -(target[idx].to(args.device) * (log + delta).log_softmax(1)).sum(1).mean()
            loss = loss + REGULARIZATION * delta.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        change = predict(model, val_base, val_features, stats, args.device, BATCH)
        history.append(dict(epoch=epoch, **score(apply_delta(val_base, change, 1.), val_counts)))
    print('FIT', condition, seed, history[-1]['correct'], round(history[-1]['ce'], 6), flush=True)
    return dict(state={key: value.detach().cpu() for key, value in model.state_dict().items()},
                delta=change, history=history, targets=diagnostics, seconds=time.perf_counter() - start)


def measurements(p, counts):
    minority, coverage = minority_values(p, counts)
    return dict(full=score(p, counts), coverage=coverage,
                minority={name: summarize(value) for name, value in minority.items()},
                vote_calibration=vote_calibration(p, counts))


def sources(args, paths):
    root = Path(__file__).resolve().parent.parent
    all_paths = (Path(__file__).resolve(), args.manifest, *paths, root / 'av_emotion/model.py',
                 root / 'inductive_fusion_20261210/study.py', root / 'marlin_transfer_20261210/study.py',
                 root / 'rater_variability_20261210/train_rater_model.py',
                 root / 'rater_variability_20261210/evaluate_minority.py', root / 'temporal_alignment_20261210/data.py',
                 root / 'temporal_alignment_20261210/evaluate.py')
    return {str(path): file_hash(path) for path in all_paths}


def develop(args, split, paths, source):
    tr, va = split['train'], split['val']
    train = (reference(args, tr, paths[0] if paths else None), pooled_features(tr, args.cache), votes(tr))
    validation = (reference(args, va, paths[1] if paths else None), pooled_features(va, args.cache), votes(va))
    stats = standardizers(train[1])
    dims = tuple(feature.shape[-1] for feature in train[1])
    models, results, audits = {}, {}, {}
    for condition in MODES:
        fits = [fit(args, condition, seed, train, validation, stats) for seed in SEEDS]
        p = apply_delta(validation[0], torch.stack([item['delta'] for item in fits]).mean(0), 1.)
        path = args.out / f'{condition}.pt'
        bundle(path, dict(dims=dims, stats=stats, states=[item['state'] for item in fits]))
        models[condition] = file_hash(path)
        results[condition] = measurements(p, validation[2])
        audits[condition] = {str(seed): {k: row[k] for k in ('history', 'targets', 'seconds')}
                             for seed, row in zip(SEEDS, fits, strict=True)}
        save_predictions(args.out / f'val_{condition}.csv', va, p)
    write_json(args.out / 'training_audit.json', audits)
    top1 = max(MODES, key=lambda key: (results[key]['full']['correct'], -results[key]['full']['ce']))
    minor = min(MODES, key=lambda key: (results[key]['minority']['conditional_minority_ce']['value'],
                                        -results[key]['full']['correct']))
    lock = dict(conditions=MODES, winners={'top1': top1, 'conditional_minority_ce': minor},
                evaluation_comparisons=('real_vs_shuffle', 'real_vs_matched_prior'),
                reference=args.reference, sources=source, model_sha256=models,
                streams=STREAMS, seeds=SEEDS, epochs=args.epochs, batch_size=BATCH,
                learning_rate=.0015, weight_decay=.02, regularization=REGULARIZATION,
                device=str(args.device), torch_version=str(torch.__version__), validation=results,
                assessment='Each condition uses the same fixed last epoch. No test-based model selection.',
                cache_path=str(args.cache), train_count=len(tr), validation_count=len(va))
    write_json(args.out / 'locked.json', lock)
    print('LOCKED', lock['winners'], flush=True)


def test(args, rows, source):
    lock = read_json(args.out / 'locked.json')
    if (lock['reference'] != args.reference or lock['sources'] != source
            or lock['device'] != str(args.device) or lock['torch_version'] != str(torch.__version__)
            or lock['cache_path'] != str(args.cache)):
        raise ValueError('Evaluation inputs differ from the validation lock.')
    prediction_path = reference_paths(args.root, 'suffix', 'test') if args.reference == 'beit_oof' else None
    base = reference(args, rows, prediction_path)
    features, counts = pooled_features(rows, args.cache), votes(rows)
    results, predictions = {}, {}
    for condition in lock['conditions']:
        path = args.out / f'{condition}.pt'
        if file_hash(path) != lock['model_sha256'][condition]:
            raise ValueError(f'Locked weights have changed for {condition}.')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = ClipResidual('soft_av', saved['dims'], torch.ones(1)).to(args.device)
        residuals = []
        for state in saved['states']:
            model.load_state_dict(state)
            residuals.append(predict(model, base, features, saved['stats'], args.device, BATCH))
        p = apply_delta(base, torch.stack(residuals).mean(0), 1.)
        predictions[condition] = p
        results[condition] = measurements(p, counts)
        save_predictions(args.out / f'test_{condition}.csv', rows, p)
    actors = [str(row['group_id']) for row in rows]
    outcome, _ = minority_values(predictions['real'], counts)
    pairs = {}
    for condition in ('shuffle', 'matched_prior'):
        baseline, _ = minority_values(predictions[condition], counts)
        pairs[f'real_vs_{condition}'] = dict(
            accuracy=paired_stats(predictions[condition], predictions['real'], counts, actors),
            minority=paired_comparisons(baseline, outcome, actors, BOOTSTRAP_DRAWS, 2107))
    report = dict(winners=lock['winners'], results=results, paired=pairs, reference=args.reference,
                  test_reference_sha256=file_hash(prediction_path) if prediction_path else None,
                  split='historical CREMA-D test, exploratory', delta_direction='real minus control')
    write_json(args.out / 'test_results.json', report)
    print('TEST', {key: (result['full']['correct'], round(result['full']['ce'], 6),
                        round(result['minority']['conditional_minority_ce']['value'], 6))
                   for key, result in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('develop', 'test'))
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--manifest', type=Path, default=Path('manifests/crema_d.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    parser.add_argument('--epochs', type=int, default=9)
    parser.add_argument('--reference', choices=('uniform', 'beit_oof'), default='uniform')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Epoch count must be positive.')
    args.root = args.root.resolve()
    for name in ('cache', 'manifest', 'out'):
        setattr(args, name, args.root / getattr(args, name))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    split = read_manifest(args.manifest)
    paths = reference_paths(args.root, 'suffix', 'develop') if args.reference == 'beit_oof' else []
    record = sources(args, paths)
    if args.phase == 'develop':
        if (args.out / 'locked.json').exists():
            raise FileExistsError('Choose a new output directory for development.')
        develop(args, split, paths, record)
    elif not (args.out / 'test_results.json').exists():
        test(args, split['test'], record)


if __name__ == '__main__':
    main()
