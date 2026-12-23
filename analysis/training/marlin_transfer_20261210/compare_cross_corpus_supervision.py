"""Evaluate the locked CREMA-D vote supervision controls on a target corpus."""

import argparse
from pathlib import Path

import numpy as np
import torch

from inductive_fusion_20261210.study import apply_delta, predict
from marlin_transfer_20261210 import study_frozen_routing_transfer as transfer
from rater_variability_20261210.train_rater_model import ClipResidual, pooled_features
from temporal_alignment_20261210.data import file_hash, read_json, save_predictions, write_json


ARMS = ("real", "shuffle", "matched_prior")


def report_accuracy_difference(before, after, votes, eligible, rows):
    actors = np.array([row["group_id"] for row in rows])
    groups = np.unique(actors)
    y = votes.argmax(axis=1)
    before_hit = before.argmax(axis=1) == y
    after_hit = after.argmax(axis=1) == y
    fixed = ~before_hit & after_hit
    introduced = before_hit & ~after_hit
    group_counts = []
    for actor in groups:
        mask = eligible & (actors == actor)
        group_counts.append((mask.sum(), (mask & fixed).sum() - (mask & introduced).sum()))
    by_actor = np.array(group_counts)
    simulated = by_actor[np.random.default_rng(2107).integers(
        len(groups), size=(3000, len(groups))
    )].sum(axis=1)
    usable = simulated[:, 0] > 0
    return {
        "fixed": int((eligible & fixed).sum()),
        "introduced": int((eligible & introduced).sum()),
        "denominator": int(eligible.sum()),
        "percentile_ci_95": np.quantile(
            simulated[usable, 1] / simulated[usable, 0], [.025, .975]
        ).tolist(),
    }


def evaluate(args):
    classes, splits = transfer.read_target(args.manifest, args.dataset)
    rows = splits["test"]
    if not rows:
        raise ValueError("The target manifest must have test clips.")
    receipt = read_json(args.features / "features_complete.json")
    if receipt["manifest_sha256"] != file_hash(args.manifest):
        raise ValueError("The feature receipt belongs to a different manifest.")
    lock_file = args.source / "locked.json"
    lock = read_json(lock_file)
    if lock["reference"] != "uniform":
        raise ValueError("Expected source models trained from the uniform reference.")
    shared_labels = [label for label in transfer.CLASSES if label in classes]
    source_indices = [transfer.CLASSES.index(label) for label in shared_labels]
    target_indices = [classes.index(label) for label in shared_labels]
    counts = transfer.votes(rows)
    shared_counts = counts[:, target_indices]
    keep = shared_counts.sum(axis=1) > 0
    unique = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1
    eligible = unique & np.isin(counts.argmax(axis=1), target_indices)
    if not eligible.any():
        raise ValueError("No clip has a unique original winner among the shared classes.")
    scored_rows = [dict(row, votes=[row["votes"][i] for i in target_indices])
                   for row, retain in zip(rows, keep, strict=True) if retain]
    features = pooled_features(rows, args.features / "cache")
    base = torch.full((len(rows), len(transfer.CLASSES)), 1 / len(transfer.CLASSES))
    probabilities, metrics = {}, {}
    args.out.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        path = args.source / f"{arm}.pt"
        if file_hash(path) != lock["model_sha256"][arm]:
            raise ValueError(f"Frozen source weight mismatch: {arm}")
        saved = torch.load(path, weights_only=True, map_location="cpu")
        model = ClipResidual("soft_av", saved["dims"], torch.ones(1))
        deltas = []
        for state in saved["states"]:
            model.load_state_dict(state, strict=True)
            deltas.append(predict(model, base, features, saved["stats"], "cpu", 128))
        raw = apply_delta(base, torch.stack(deltas).mean(0), 1.)
        shared = raw[:, source_indices]
        shared /= shared.sum(axis=1, keepdims=True)
        probabilities[arm] = shared
        projected = shared[keep]
        metrics[arm] = transfer.classification(projected, shared_counts[keep])
        hits = (counts.argmax(axis=1) == np.array(target_indices)[shared.argmax(axis=1)]) & eligible
        metrics[arm]["original_winner_top1_shared"] = {
            "accuracy": float(hits.sum() / eligible.sum()),
            "correct": int(hits.sum()),
            "eligible": int(eligible.sum()),
        }
        save_predictions(args.out / f"{arm}_shared_test.csv", scored_rows, projected)
        print("RESULT", arm, int(hits.sum()), int(eligible.sum()), metrics[arm]["ce"], flush=True)
    paired = {}
    for arm in ("shuffle", "matched_prior"):
        after, before = probabilities["real"], probabilities[arm]
        paired[arm] = {
            "original_winner_top1_shared": report_accuracy_difference(
                before, after, shared_counts, eligible, rows
            ),
            "projected_classification": transfer.pair(
                before[keep], after[keep], shared_counts[keep], scored_rows
            ),
        }
    write_json(args.out / "results.json", {
        "protocol": "CREMA-D locked source arms, no target fitting, shared response classes only.",
        "target": args.dataset,
        "manifest_sha256": file_hash(args.manifest),
        "code_sha256": file_hash(Path(__file__)),
        "source_lock_sha256": file_hash(lock_file),
        "source_weights_sha256": {arm: lock["model_sha256"][arm] for arm in ARMS},
        "test_clips": len(rows),
        "test_actors": sorted({row["group_id"] for row in rows}),
        "shared_classes": shared_labels,
        "projected_clips": int(keep.sum()),
        "excluded_vote_fraction": float(1 - shared_counts.sum() / counts.sum()),
        "results": metrics,
        "real_minus_control": paired,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source", type=Path, default=Path("runs/crema_supervision_controls_20261210"))
    for name in ("manifest", "features", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args)


if __name__ == "__main__":
    main()
