"""Fit and evaluate a small vote-distribution calibrator on saved predictions."""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Predictions:
    ids: list[str]
    groups: np.ndarray
    counts: np.ndarray
    base: np.ndarray
    alternate: np.ndarray


TEMPERATURES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.35)
ALTERNATE_WEIGHTS = (0.0, 0.25, 0.5)
IDENTITY = (1.0, 0.0)
MAX_MINORITY_INCREASE = 0.005


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(base_path, alternate_path):
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result = {row["clip_id"]: row for row in rows}
        if not rows or len(result) != len(rows):
            raise ValueError(f"Empty or duplicate predictions: {path}")
        return result

    base, alternate = read(base_path), read(alternate_path)
    if base.keys() != alternate.keys():
        raise ValueError("Prediction files cover different clip IDs")
    ids = list(base)
    groups = np.asarray([str(base[clip]["speaker_id"]) for clip in ids])
    counts = np.asarray([json.loads(base[clip]["vote_counts"]) for clip in ids], dtype=int)
    alt_counts = np.asarray([json.loads(alternate[clip]["vote_counts"]) for clip in ids], dtype=int)
    if not np.array_equal(counts, alt_counts) or groups.tolist() != [
        str(alternate[clip]["speaker_id"]) for clip in ids
    ]:
        raise ValueError("Prediction files disagree on votes or actor IDs")
    if (counts < 0).any() or (counts.sum(1) <= 0).any():
        raise ValueError("Invalid vote counts")
    matrices = tuple(
        np.asarray([json.loads(batch[clip]["probabilities"]) for clip in ids], dtype=float)
        for batch in (base, alternate)
    )
    for matrix in matrices:
        if (
            matrix.shape != counts.shape or not np.isfinite(matrix).all()
            or (matrix < 0).any() or not np.allclose(matrix.sum(1), 1)
        ):
            raise ValueError("Invalid or misaligned probabilities")
    return Predictions(ids, groups, counts, *matrices)


def calibrated(base, alternate, temperature, alternate_weight):
    p = base * (1 - alternate_weight) + alternate * alternate_weight
    if temperature == 1:
        return p
    p = np.power(p, 1 / temperature)
    return p / p.sum(1, keepdims=True)


def per_clip(p, counts):
    row = np.arange(len(p))
    q = counts / counts.sum(1, keepdims=True)
    winners = counts.argmax(1)
    unique = (counts == counts.max(1, keepdims=True)).sum(1) == 1
    minor_q, minor_p = q.copy(), p.copy()
    minor_q[row, winners] = minor_p[row, winners] = 0
    qmass, pmass = minor_q.sum(1), minor_p.sum(1)
    eligible = unique & (qmass > 0)
    minor_q /= qmass.clip(1e-12)[:, None]
    minor_p /= pmass.clip(1e-12)[:, None]
    return {
        "cross_entropy": -(q * np.log(p.clip(1e-12))).sum(1),
        "brier": ((q - p) ** 2).sum(1),
        "minority_mass_absolute_error": np.where(unique, abs(qmass - pmass), np.nan),
        "conditional_minority_ce": np.where(
            eligible, -(minor_q * np.log(minor_p.clip(1e-12))).sum(1), np.nan
        ),
        "top1": np.where(unique, winners == p.argmax(1), np.nan),
    }


def summary(metrics, selected=None):
    return {
        name: {
            "value": float(values[~np.isnan(values)].mean()) if (~np.isnan(values)).any() else None,
            "clips": int(np.isfinite(values).sum()),
        }
        for name, all_values in metrics.items()
        for values in (all_values if selected is None else all_values[selected],)
    }


def fit(pred, mask):
    base = summary(per_clip(pred.base, pred.counts), mask)
    best = (base["cross_entropy"]["value"], 0, 0, IDENTITY)
    baseline_minority = base["conditional_minority_ce"]["value"]
    for t in TEMPERATURES:
        for w in ALTERNATE_WEIGHTS:
            metrics = summary(per_clip(calibrated(pred.base, pred.alternate, t, w), pred.counts), mask)
            minority_ce = metrics["conditional_minority_ce"]["value"]
            if baseline_minority is not None and minority_ce > baseline_minority + MAX_MINORITY_INCREASE:
                continue
            best = min(best, (metrics["cross_entropy"]["value"], abs(t - 1), w, (t, w)))
    return best[-1]


def lock(args):
    pred = load(args.base, args.alternate)
    groups = np.unique(pred.groups)
    if len(groups) < 3:
        raise ValueError("Actor-held-out validation needs at least three actors")
    oof = np.empty_like(pred.base)
    choices = {}
    for group in groups:
        outer = pred.groups == group
        choice = fit(pred, ~outer)
        choices[group] = choice
        oof[outer] = calibrated(pred.base[outer], pred.alternate[outer], *choice)
    reference = summary(per_clip(pred.base, pred.counts))
    validation = summary(per_clip(oof, pred.counts))
    passes = (
        validation["cross_entropy"]["value"] < reference["cross_entropy"]["value"]
        and validation["conditional_minority_ce"]["value"]
        <= reference["conditional_minority_ce"]["value"] + MAX_MINORITY_INCREASE
    )
    choice = fit(pred, np.ones(len(pred.ids), dtype=bool)) if passes else IDENTITY
    return {
        "procedures": "Leave-one-actor-out validation, then refit on validation only if overall CE improves without minority CE rising by >0.005.",
        "temperature_grid": TEMPERATURES,
        "alternate_weight_grid": ALTERNATE_WEIGHTS,
        "validation_base_sha256": digest(args.base),
        "validation_alternate_sha256": digest(args.alternate),
        "validation_groups": groups.tolist(),
        "fold_parameters": choices,
        "validation_base": reference,
        "validation_out_of_fold": validation,
        "selected": choice,
        "accepted_by_validation": bool(passes),
    }


def evaluate(args):
    settings = json.loads(args.lock.read_text(encoding="utf-8"))
    pred = load(args.base, args.alternate)
    if set(pred.groups).intersection(settings["validation_groups"]):
        raise ValueError("Validation and evaluation actors overlap")
    chosen = calibrated(pred.base, pred.alternate, *settings["selected"])
    base_scores = per_clip(pred.base, pred.counts)
    chosen_scores = per_clip(chosen, pred.counts)
    groups = np.unique(pred.groups)
    rng = np.random.default_rng(20261213)
    bootstrap = rng.integers(len(groups), size=(3000, len(groups)))
    comparisons = {}
    for name, values in chosen_scores.items():
        difference = values - base_scores[name]
        totals = np.asarray([np.nansum(difference[pred.groups == group]) for group in groups])
        counts = np.asarray([np.isfinite(difference[pred.groups == group]).sum() for group in groups])
        draw_counts = counts[bootstrap].sum(1)
        valid_draws = draw_counts > 0
        draws = totals[bootstrap].sum(1)[valid_draws] / draw_counts[valid_draws]
        comparisons[name] = {
            "difference": float(np.nanmean(difference)) if counts.sum() else None,
            "actor_bootstrap_ci95": np.quantile(draws, (0.025, 0.975)).tolist() if len(draws) else None,
        }
    with args.out.with_suffix(".csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("clip_id", "speaker_id", "vote_counts", "probabilities"))
        for clip, group, counts, probabilities in zip(pred.ids, pred.groups, pred.counts, chosen, strict=True):
            writer.writerow((clip, group, json.dumps(counts.tolist()), json.dumps(probabilities.tolist())))
    return {
        "lock_sha256": digest(args.lock),
        "test_base_sha256": digest(args.base),
        "test_alternate_sha256": digest(args.alternate),
        "test_groups": groups.tolist(),
        "selected": settings["selected"],
        "base": summary(base_scores),
        "calibrated": summary(chosen_scores),
        "paired": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    for phase in ("lock", "evaluate"):
        command = subparsers.add_parser(phase)
        for name in ("base", "alternate", "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
        if phase == "evaluate":
            command.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    report = lock(args) if args.phase == "lock" else evaluate(args)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(args.out, report["selected"], flush=True)


if __name__ == "__main__":
    main()
