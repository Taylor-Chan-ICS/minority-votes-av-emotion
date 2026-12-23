"""Cross-check the headline numbers, fold membership and archived source hashes."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    check(math.isclose(float(x), float(y), abs_tol=1e-10), f"{x} differs from {y}")


def main():
    config = read_json(ROOT / "configs/folds.json")
    actors = [a for fold in config["folds"] for a in fold]
    held = set(config["test_split_excluded"])
    check(len(config["folds"]) == 4 and len(actors) == len(set(actors)) == 77, "Fold membership")
    check(len(held) == 14 and held.isdisjoint(actors), "Historical test split")
    hashes = 0
    for source, digest in config["sources"].items():
        if source == "manifests/crema_d.json":
            continue  # Verified separately by prepare_crema.py
        if source == "cross_fit_entry":
            source = "crema_supervision_group_cv_20261213.py"
        path = ROOT / "analysis/training" / source
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Hash mismatch in {source}")
        hashes += 1
    print(f"Four actor folds, 77 development actors, 14 excluded. {hashes} source hashes match.")

    rows = {(row["run"], row["metric"]): row for row in read_csv("primary.csv")}
    def score(arm, metric, n):
        row = rows["cv_oof_" + arm, metric]
        check(int(row["n"]) == n, f"Unexpected denominator for {metric}")
        close(float(row["sum"]) / n, row["mean"])
        return float(row["mean"])

    for arm in ("shuffle", "real"):
        score(arm, "CE", 6296)
        score(arm, "acc", 5956)
    a, b = [score(arm, "mCE", 5006) for arm in ("shuffle", "real")]
    est = read_json(RESULTS / "primary.json")["estimands"]["mCE"]
    check((est["actors"], est["negative"], est["n"]) == (77, 63, 5006), "Actor counts")
    close(b - a, est["mean"])
    intervals = {v["source_key"]: v for v in read_csv("intervals.csv")}
    for field, value in zip(("lower_95", "upper_95"), est["ci"]):
        close(intervals["mCE"][field], value)
    close(intervals["mCE"]["paired_minus_control_nats"], b - a)
    check((round(a, 4), round(b, 4)) == (1.2118, 1.1788), "Conditional CE")
    print(f"Conditional CE on 5,006 clips: {a:.4f} to {b:.4f}. Difference {b-a:+.4f} nats.")
    u, v = [score(arm, "pair", 3894) for arm in ("shuffle", "real")]
    close(u * 3894, 2215)
    close(v * 3894, 2295)
    print(f"Top-two set on 3,894 clips: {u:.2%} to {v:.2%} ({100*(v-u):+.2f} pp).")

    results = read_json(RESULTS / "results.json")
    check(results["total_fits"] == 252, "Lightweight fit count")
    av = results["metrics"]["AV"]
    paired, mean, shuffle = [av[k]["conditional"][1] for k in ("paired", "mean", "shuffle")]
    close(paired - mean, intervals["AV_paired-mean"]["paired_minus_control_nats"])
    close(paired - shuffle, intervals["AV_paired-shuffle"]["paired_minus_control_nats"])
    share = (shuffle - mean) / (shuffle - paired)
    check(round(100 * share) == 54, "Fraction of the gap closed")
    print(f"Lightweight study: 252 fits. Group mean closes {share:.0%} of the gap.")


if __name__ == "__main__":
    main()
