"""Score six-class CREMA-D predictions and the accuracy of non-majority votes."""

import argparse
from pathlib import Path

import numpy as np

from temporal_alignment_20261210.data import (
    CLASSES, file_hash, load_predictions, read_manifest, votes, write_json,
)
from temporal_alignment_20261210.evaluate import score


METRICS = {
    'minority_mass_mae': 'Absolute error in total share outside the unique observed winner.',
    'conditional_minority_ce': 'Cross-entropy of the five renormalized non-winning shares.',
    'conditional_minority_brier': 'Squared L2 error of the five renormalized non-winning shares.',
    'full_total_variation': 'Half the L1 distance between the predicted and observed six-class shares.',
    'conditional_total_variation': 'Half the L1 distance between the renormalized non-winning shares.',
    'conditional_runner_up_accuracy': 'After removing the observed winner, require a unique predicted runner-up matching the unique observed runner-up. Predicted ties count as misses.',
    'conditional_runner_up_set_hit': 'Among predicted tied maxima after removal of the winner, the fraction that are observed top non-winning choices. Includes observed runner-up ties.',
    'raw_runner_up_accuracy': 'Second predicted category in the unmodified six-class output must match the observed unique runner-up. Tied first or second predictions count as misses.',
    'raw_top_two_set_accuracy': 'The two highest predicted categories must equal the top two observed classes, in either order. A tie at the predicted second-to-third cutoff counts as a miss.',
}


def minority_values(probabilities, counts):
    """Return per-clip values on explicitly defined, label-only subsets."""
    q = counts / counts.sum(axis=1, keepdims=True)
    primary = counts.argmax(axis=1)
    unique_primary = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1
    keep = np.arange(counts.shape[1]) != primary[:, None]
    other_counts = np.where(keep, counts, -1)
    runner_max = other_counts.max(axis=1, keepdims=True)
    observed_set = keep & (other_counts == runner_max)
    minority = unique_primary & (runner_max[:, 0] > 0)
    unique_second = minority & (observed_set.sum(axis=1) == 1)

    q_other = q * keep
    p_other = probabilities * keep
    true_mass = q_other.sum(axis=1, keepdims=True)
    predicted_mass = p_other.sum(axis=1, keepdims=True)
    q_cond = q_other / np.where(true_mass > 0, true_mass, 1)
    # A one-hot probability vector has no conditional ranking among the other labels.
    p_cond = np.divide(p_other, predicted_mass, out=keep.astype(float) / (counts.shape[1] - 1),
                       where=predicted_mass > 0)
    predicted_other = np.where(keep, probabilities, -1)
    predicted_set = keep & (predicted_other == predicted_other.max(axis=1, keepdims=True))
    agreement = (observed_set & predicted_set).sum(axis=1)
    num_predicted = predicted_set.sum(axis=1)

    ranking = np.argsort(-probabilities, axis=1, kind='stable')
    values = np.take_along_axis(probabilities, ranking[:, :3], axis=1)
    unique_first_pred = values[:, 0] > values[:, 1]
    clear_top_two = values[:, 1] > values[:, 2]
    second_matches = observed_set[np.arange(len(counts)), ranking[:, 1]]
    correct_pair = ((ranking[:, :2] == primary[:, None]).any(axis=1)
                    & np.take_along_axis(observed_set, ranking[:, :2], axis=1).any(axis=1))

    measurements = {
        'full_total_variation': 0.5 * np.abs(probabilities - q).sum(axis=1),
        'conditional_total_variation': np.where(minority, 0.5 * np.abs(p_cond - q_cond).sum(axis=1), np.nan),
        'minority_mass_mae': np.where(unique_primary, np.abs(predicted_mass - true_mass)[:, 0], np.nan),
        'conditional_minority_ce': np.where(minority, -(q_cond * np.log(np.maximum(p_cond, 1e-12))).sum(axis=1), np.nan),
        'conditional_minority_brier': np.where(minority, np.square(p_cond - q_cond).sum(axis=1), np.nan),
        'conditional_runner_up_accuracy': np.where(unique_second, (agreement == 1) & (num_predicted == 1), np.nan),
        'conditional_runner_up_set_hit': np.where(minority, agreement / num_predicted, np.nan),
        'raw_runner_up_accuracy': np.where(unique_second, second_matches & unique_first_pred & clear_top_two, np.nan),
        'raw_top_two_set_accuracy': np.where(unique_second, correct_pair & clear_top_two, np.nan),
    }
    coverage = {
        'all_clips': len(counts),
        'unique_primary': int(unique_primary.sum()),
        'tied_primary': int((~unique_primary).sum()),
        'unanimous': int((unique_primary & ~minority).sum()),
        'with_minority_votes_and_unique_primary': int(minority.sum()),
        'unique_positive_runner_up': int(unique_second.sum()),
        'tied_positive_runner_up': int((minority & ~unique_second).sum()),
        'uniform_fallback_zero_predicted_minority_mass': int((minority & (predicted_mass[:, 0] == 0)).sum()),
        'conditional_prediction_ties_on_unique_runner_up': int((unique_second & (num_predicted > 1)).sum()),
        'raw_ranking_prediction_ties_on_unique_runner_up': int((unique_second & ~(unique_first_pred & clear_top_two)).sum()),
    }
    return measurements, coverage


def summarize(data):
    present = data[np.isfinite(data)]
    return {'value': float(present.mean()) if len(present) else None, 'clips': len(present)}


def by_emotion(probabilities, counts):
    """Report the minority share error for each class on clips where it did not win."""
    nclasses = counts.shape[1]
    unique = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1
    keep = np.arange(nclasses) != counts.argmax(axis=1)[:, None]
    observed = counts * keep
    n = observed.sum(axis=1, keepdims=True)
    q = observed / np.maximum(n, 1)
    remaining = probabilities * keep
    mass = remaining.sum(axis=1, keepdims=True)
    p = np.divide(remaining, mass, out=keep.astype(float) / (nclasses - 1), where=mass > 0)
    values = {}
    for index, label in enumerate(CLASSES):
        include = unique & (n[:, 0] > 0) & keep[:, index]
        received_votes = include & (counts[:, index] > 0)
        error = p[:, index] - q[:, index]
        values[label] = dict(mean_absolute_error_on_nonwinning_clips=summarize(abs(error[include])),
                             bias_on_nonwinning_clips=summarize(error[include]),
                             mean_absolute_error_when_voted=summarize(abs(error[received_votes])),
                             predicted_share_without_votes=summarize(p[include & ~received_votes, index]))
    return values


def vote_calibration(probabilities, counts):
    """Fixed-width classwise calibration against soft vote shares on all clips."""
    bins = 10
    q = counts / counts.sum(axis=1, keepdims=True)
    indices = np.minimum((probabilities * bins).astype(int), bins - 1)
    result = {}
    for index, label in enumerate(CLASSES):
        bucket = indices[:, index]
        size = np.bincount(bucket, minlength=bins)
        predicted_sum = np.bincount(bucket, weights=probabilities[:, index], minlength=bins)
        observed_sum = np.bincount(bucket, weights=q[:, index], minlength=bins)
        result[label] = dict(weighted_gap=float(np.abs(predicted_sum - observed_sum).sum()/len(q)), bins=[
            dict(lower=j/bins, upper=(j+1)/bins, clips=int(size[j]),
                 mean_prediction=float(predicted_sum[j]/size[j]), mean_vote_share=float(observed_sum[j]/size[j]))
            for j in range(bins) if size[j]
        ])
    return dict(macro_gap=float(np.mean([row['weighted_gap'] for row in result.values()])), by_emotion=result)


def paired_comparisons(first, second, actors, draws, seed):
    """Pair outcomes by clip and resample complete actors for percentile intervals."""
    _, actor_index = np.unique(actors, return_inverse=True)
    n_actors = int(actor_index.max()) + 1
    rng = np.random.default_rng(seed)
    samples = rng.integers(n_actors, size=(draws, n_actors))
    report = {}
    for name in METRICS:
        diff = second[name] - first[name]
        use = np.isfinite(diff)
        sums = np.bincount(actor_index[use], weights=diff[use], minlength=n_actors)
        sizes = np.bincount(actor_index[use], minlength=n_actors)
        summarize_diff = summarize(diff)
        if use.any():
            samples_n = sizes[samples].sum(axis=1)
            valid = samples_n > 0
            deltas = sums[samples[valid]].sum(axis=1) / samples_n[valid]
            interval = np.quantile(deltas, [0.025, 0.975]).tolist() if valid.any() else None
        else:
            interval = None
        report[name] = {'difference': summarize_diff['value'], 'clips': summarize_diff['clips'],
                        'actors': int((sizes > 0).sum()), 'percentile_ci_95': interval}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('manifests/crema_d.json'))
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--prediction', action='append', nargs=2, metavar=('NAME', 'CSV'), required=True)
    parser.add_argument('--baseline', help='Name of an input prediction for paired actor bootstrap.')
    parser.add_argument('--bootstrap-draws', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=2107)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sources = {name: Path(path) for name, path in args.prediction}
    if len(sources) != len(args.prediction) or (args.baseline and args.baseline not in sources):
        parser.error('Prediction names must be unique and include the baseline when specified.')
    if args.bootstrap_draws < 1 or args.seed < 0:
        parser.error('Bootstrap draws must be positive and seed nonnegative.')

    rows = read_manifest(args.manifest)[args.split]
    counts = votes(rows).astype(np.float64)
    actors = [str(row['group_id']) for row in rows]
    per_clip, results = {}, {}
    for name, path in sources.items():
        p = load_predictions(path, rows).astype(np.float64)
        p /= p.sum(axis=1, keepdims=True)
        full = score(p, counts)
        per_clip[name], coverage = minority_values(p, counts)
        results[name] = {'predictions_path': str(path), 'predictions_sha256': file_hash(path),
                         'full': {key: full[key] for key in ('correct', 'n', 'total', 'accuracy', 'macro_f1', 'ce', 'brier')},
                         'coverage': coverage, 'minority': {metric: summarize(value) for metric, value in per_clip[name].items()},
                         'per_emotion': by_emotion(p, counts), 'vote_calibration': vote_calibration(p, counts)}

    paired = {name: paired_comparisons(per_clip[args.baseline], value, actors, args.bootstrap_draws, args.seed)
              for name, value in per_clip.items() if args.baseline and name != args.baseline}
    report = {
        'split': args.split,
        'split_note': 'Historical holdout, repeatedly accessed, exploratory' if args.split == 'test' else 'Development validation actors',
        'classes': CLASSES, 'actor_count': len(set(actors)),
        'manifest_path': str(args.manifest), 'manifest_sha256': file_hash(args.manifest),
        'definitions': METRICS,
        'calibration_rule': 'For each emotion, bin predicted probabilities into ten equal-width bins. '
                            'Compare the mean prediction with the mean observed vote share in each bin. '
                            'Weight the absolute gaps by clip count, then average equally across classes.',
        'conditional_rule': 'Remove the observed unique winner during scoring. Renormalize the other five categories. '
                            'For zero predicted minority mass, use a uniform conditional distribution. '
                            'Only clips with at least one minority vote enter conditional metrics. '
                            'These are conditional diagnostics using the label as an anchor.',
        'comparison': {'baseline': args.baseline, 'difference': 'candidate minus baseline',
                       'resampling': 'paired percentile bootstrap of complete actors', 'draws': args.bootstrap_draws, 'seed': args.seed},
        'models': results, 'paired': paired,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
