"""Repeat the fixed CREMA-D supervision controls on development-only actor folds."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from inductive_fusion_20261210.study import apply_delta
from marlin_transfer_20261210.study import standardizers
from rater_variability_20261210.evaluate_minority import minority_values, paired_comparisons
from rater_variability_20261210.study_supervision_controls import (
    BOOTSTRAP_DRAWS, SEEDS, fit, measurements, reference, sources,
)
from rater_variability_20261210.train_rater_model import pooled_features
from temporal_alignment_20261210.data import file_hash, read_manifest, save_predictions, votes, write_json
from temporal_alignment_20261210.evaluate import paired_stats


ARMS = ("real", "shuffle", "matched_prior")
FOLDS = 4
FOLD_SEED = 20261213


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/crema_d.json"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    args = parser.parse_args()
    args.epochs, args.reference = 9, "uniform"
    torch.set_num_threads(2)

    splits = read_manifest(args.manifest)
    rows = list(splits["train"]) + list(splits["val"])
    groups = np.asarray([str(row["group_id"]) for row in rows])
    actor_ids = np.unique(groups)
    sealed = {str(row["group_id"]) for row in splits["test"]}
    if set(actor_ids) & sealed:
        raise ValueError("Historical test actors entered the development pool")
    folds = np.array_split(np.random.default_rng(FOLD_SEED).permutation(actor_ids), FOLDS)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "protocol": "Four grouped outer folds over original train+validation; all recipes fixed at nine epochs.",
        "test_split_excluded": sorted(sealed),
        "folds": [fold.tolist() for fold in folds],
        "fold_seed": FOLD_SEED,
        "model_seeds": SEEDS,
        "arms": ARMS,
        "epochs": args.epochs,
        "reference": args.reference,
        "cache": str(args.cache),
        "device": str(args.device),
        "torch": str(torch.__version__),
        "sources": sources(args, []) | {"cross_fit_entry": file_hash(Path(__file__))},
    }
    write_json(args.out / "config.json", config)

    base = reference(args, rows)
    features = pooled_features(rows, args.cache)
    counts = votes(rows)
    predictions = {arm: torch.zeros_like(base) for arm in ARMS}
    audits = defaultdict(dict)
    for fold_index, fold in enumerate(folds):
        mask = np.isin(groups, fold)
        train_idx, hold_idx = np.flatnonzero(~mask), np.flatnonzero(mask)
        train = base[train_idx], tuple(v[train_idx] for v in features), counts[train_idx]
        hold = base[hold_idx], tuple(v[hold_idx] for v in features), counts[hold_idx]
        stats = standardizers(train[1])
        for arm in ARMS:
            runs = [fit(args, arm, seed, train, hold, stats) for seed in SEEDS]
            estimates = apply_delta(hold[0], torch.stack([run["delta"] for run in runs]).mean(0), 1.)
            predictions[arm][hold_idx] = torch.as_tensor(estimates)
            audits[str(fold_index)][arm] = {
                "metrics": measurements(estimates, hold[2]),
                "training": {
                    str(seed): {k: run[k] for k in ("history", "targets", "seconds")}
                    for seed, run in zip(SEEDS, runs, strict=True)
                },
            }
        write_json(args.out / "fold_audit.json", audits)
        print("CV_FOLD_COMPLETE", fold_index + 1, len(fold), len(hold_idx), flush=True)

    metrics, comparisons = {}, {}
    for arm, prediction in predictions.items():
        p = prediction.numpy()
        metrics[arm] = measurements(p, counts)
        save_predictions(args.out / f"oof_{arm}.csv", rows, p)
        if arm != "real":
            observed, _ = minority_values(p, counts)
            real, _ = minority_values(predictions["real"].numpy(), counts)
            comparisons[arm] = {
                "accuracy": paired_stats(p, predictions["real"].numpy(), counts, groups.tolist()),
                "minority": paired_comparisons(observed, real, groups, BOOTSTRAP_DRAWS, FOLD_SEED),
            }
    write_json(args.out / "results.json", {
        "protocol_sha256": file_hash(args.out / "config.json"),
        "clips": len(rows),
        "actors": len(actor_ids),
        "metrics": metrics,
        "real_minus_control": comparisons,
        "interval_scope": "Actor resampling of fixed out-of-fold outputs, conditional on fitted models.",
    })
    print("CREMA_GROUP_CV_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
