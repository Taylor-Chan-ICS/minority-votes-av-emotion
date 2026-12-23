"""Compare three amounts of minority supervision on identical CREMA-D actor folds."""

import argparse
from pathlib import Path

import numpy as np
import torch

from av_emotion.model import loss_weights, training_loss
from inductive_fusion_20261210.study import apply_delta, predict, slices
from marlin_transfer_20261210.study import standardizers
from rater_variability_20261210.evaluate_minority import minority_values, paired_comparisons
from rater_variability_20261210.study_supervision_controls import (
    BATCH, BOOTSTRAP_DRAWS, REGULARIZATION, SEEDS, ClipResidual, measurements, pooled_features,
    reference, sources,
)
from temporal_alignment_20261210.data import file_hash, read_json, read_manifest, save_predictions, votes, write_json
from temporal_alignment_20261210.evaluate import paired_stats


ARMS = ("standard", "fixed", "adaptive")
KAPPA = 2.0
SCALE = 2.0


def fit(args, arm, seed, base, feats, soft, anchor, beta, stats, hold, held_features):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    dims = tuple(x.shape[-1] for x in feats)
    model = ClipResidual("soft_av", dims, torch.ones(1)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    weights = torch.from_numpy(beta).to(args.device)
    targets = torch.from_numpy(soft).to(args.device)
    anchors = torch.from_numpy(anchor).to(args.device)
    steps = 0
    for _ in range(args.epochs):
        model.train()
        for index in torch.randperm(len(base), generator=rng).split(BATCH):
            log, delta = model(base[index].to(args.device), slices(feats, index, args.device), stats)
            loss = training_loss(log + delta, targets[index], anchors[index], weights[index], arm)
            loss = loss + REGULARIZATION * delta.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
    return predict(model, hold, held_features, stats, args.device, BATCH), steps


def vector_metrics(probability, counts):
    metrics, _ = minority_values(probability, counts)
    target = counts / counts.sum(1, keepdims=True)
    metrics["full_ce"] = -(target * np.log(probability.clip(1e-12))).sum(1)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/crema_d.json"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--folds", type=Path, required=True, help="The completed supervision CV config")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    args = parser.parse_args()
    args.reference = "uniform"
    torch.set_num_threads(2)
    splits = read_manifest(args.manifest)
    rows = list(splits["train"]) + list(splits["val"])
    groups = np.asarray([str(row["group_id"]) for row in rows])
    protocol = read_json(args.folds)
    folds = protocol["folds"]
    fold_groups = [group for fold in folds for group in fold]
    if len(fold_groups) != len(set(fold_groups)) or set(fold_groups) != set(groups):
        raise ValueError("Fold config must partition the development actors exactly")
    excluded = {str(row["group_id"]) for row in splits["test"]}
    if excluded & set(groups) or sorted(excluded) != protocol["test_split_excluded"]:
        raise ValueError("Historical test actors must remain excluded")
    if protocol["model_seeds"] != list(SEEDS) or protocol["reference"] != args.reference:
        raise ValueError("The supervision CV used a different seed or reference setting")
    args.epochs = protocol["epochs"]
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {
        "fold_config_sha256": file_hash(args.folds), "manifest_sha256": file_hash(args.manifest),
        "code_sha256": file_hash(Path(__file__)), "sources": sources(args, []),
        "folds": folds, "excluded_test_actors": sorted(excluded), "seeds": SEEDS,
        "arms": ARMS, "kappa": KAPPA, "minority_scale": SCALE, "epochs": args.epochs,
        "batch_size": BATCH, "adamw_lr": 0.0015, "weight_decay": 0.02,
        "residual_regularization": REGULARIZATION, "device": str(args.device), "torch": str(torch.__version__),
    })
    base = reference(args, rows)
    feats = pooled_features(rows, args.cache)
    counts = votes(rows)
    predictions = {arm: torch.empty_like(base) for arm in ARMS}
    audits = []
    for i, fold in enumerate(folds):
        test = np.isin(groups, fold)
        train = ~test
        training_counts = counts[train]
        soft = (training_counts / training_counts.sum(1, keepdims=True)).astype(np.float32)
        anchor = training_counts.argmax(1).astype(np.int64)
        minority_mass = 1 - soft[np.arange(len(soft)), anchor]
        weights = {arm: loss_weights(training_counts, soft, anchor, arm, KAPPA, SCALE) for arm in ARMS}
        totals = {arm: float(np.dot(minority_mass.astype(np.float64), w)) for arm, w in weights.items()}
        if not np.isclose(totals["fixed"], totals["adaptive"], atol=1e-5):
            raise ValueError("Fixed and adaptive total effective loss weights differ")
        training_feats, testing_feats = tuple(x[train] for x in feats), tuple(x[test] for x in feats)
        stats = standardizers(training_feats)
        steps = {}
        for arm in ARMS:
            estimates = [
                fit(args, arm, seed, base[train], training_feats, soft, anchor, weights[arm], stats,
                    base[test], testing_feats)
                for seed in SEEDS
            ]
            probabilities = apply_delta(base[test], torch.stack([p for p, _ in estimates]).mean(0), 1.)
            predictions[arm][test] = torch.as_tensor(probabilities)
            steps[arm] = [n for _, n in estimates]
            print("FOLD", i + 1, arm, steps[arm], flush=True)
        if not steps["standard"] == steps["fixed"] == steps["adaptive"]:
            raise ValueError("Training update counts differ")
        audits.append({"fold": i + 1, "train": int(train.sum()), "heldout": int(test.sum()),
                       "steps_per_seed": steps, "minority_weight_totals": totals})
        write_json(args.out / "fold_audit.json", audits)

    estimates = {k: v.numpy() for k, v in predictions.items()}
    comparisons = {}
    for left, right in (("standard", "fixed"), ("standard", "adaptive"), ("fixed", "adaptive")):
        x, y = estimates[left], estimates[right]
        comparisons[f"{right}_minus_{left}"] = {
            "accuracy": paired_stats(x, y, counts, groups.tolist()),
            "distribution": paired_comparisons(vector_metrics(x, counts), vector_metrics(y, counts),
                                               groups, BOOTSTRAP_DRAWS, protocol["fold_seed"]),
        }
    for arm in ARMS:
        save_predictions(args.out / f"oof_{arm}.csv", rows, estimates[arm])
    write_json(args.out / "results.json", {
        "actors": len(set(groups)), "clips": len(rows),
        "metrics": {arm: measurements(estimates[arm], counts) for arm in ARMS},
        "comparisons": comparisons,
    })
    print("ALIGNED_LOSS_CV_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
