"""Rebuild the paper's CREMA-D label manifests from the official vote table."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis/training"))
from av_emotion.prepare_data import CLASSES, SPLITS, assign_groups

EXCLUDED = {"1064_IEO_DIS_MD", "1064_TIE_SAD_XX", "1076_MTI_NEU_XX", "1076_MTI_SAD_XX"}


def build(source):
    votes = {}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if not row[""].startswith("3"):
                continue
            clip = row["fileName"]
            counts = [int(row[label]) for label in "ADFHNS"]
            if (clip in votes or min(counts) < 0 or sum(counts) == 0
                    or sum(counts) != int(row["numResponses"])):
                raise ValueError(f"Invalid or duplicate audiovisual entry for {clip}")
            votes[clip] = counts
    if len(votes) != 7442 or not EXCLUDED.issubset(votes):
        raise ValueError("Expected the original 7,442 joint audiovisual entries.")
    kept = sorted(votes.keys() - EXCLUDED)
    groups = assign_groups({k.split("_")[0] for k in kept}, (63, 14, 14), 13)
    classes = list(CLASSES["crema_d"])
    samples = []
    for clip in kept:
        actor = clip.split("_")[0]
        samples.append(dict(dataset="crema_d", clip_id=clip, path=f"CREMA-D/VideoFlash/{clip}.flv",
                            group_id=actor, source_id=clip, split=groups[actor], votes=votes[clip]))
    splits = {}
    for name in SPLITS:
        rows = [s for s in samples if s["split"] == name]
        leads = Counter(v.index(max(v)) for v in (s["votes"] for s in rows) if v.count(max(v)) == 1)
        splits[name] = dict(clips=len(rows), groups=sorted({s["group_id"] for s in rows}),
                            missing_or_invalid_media=0,
                            vote_counts=dict(zip(classes, map(sum, zip(*(s["votes"] for s in rows))))),
                            unique_top_support={label: leads[i] for i, label in enumerate(classes)})
    # Reproduce the historical manifest metadata. This does not inspect local media.
    return dict(dataset="crema_d", classes=classes, split_seed=13, splits=splits,
                excluded_labels={"exclude_author_issue": len(EXCLUDED)}, ready_for_training=True,
                training_readiness_problems=[], samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("votes", type=Path, help="CREMA-D/processedResults/tabulatedVotes.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--check-media", action="store_true", help="Check FLV headers for development clips")
    args = parser.parse_args()
    manifest = build(args.votes)
    cfg = (ROOT / "configs/folds.json").read_bytes()
    expected = json.loads(cfg)["sources"]["manifests/crema_d.json"]
    raw = (json.dumps(manifest) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Vote manifest differs from the original training run. Check the input version.")
    analysis = args.output_root / "analysis"
    if args.check_media:
        for row in manifest["samples"]:
            if row["split"] != "test":
                path = analysis / "training" / row["path"]
                with path.open("rb") as f:
                    if f.read(3) != b"FLV":
                        raise ValueError(f"Invalid FLV header or Git LFS pointer at {path}")
    fields = ("clip_id", "group_id", "votes", "split")
    compact = dict(classes=manifest["classes"], samples=[
        {k: row[k] for k in fields} for row in manifest["samples"]])
    outputs = {"training/manifests/crema_d.json": raw, "inputs/cv_config.json": cfg,
               "inputs/manifest_crema.json": json.dumps(compact, separators=(",", ":")).encode()}
    for name, data in outputs.items():
        target = analysis / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print("Training manifest SHA-256 matches. 7,438 clips, 6,296 development clips.")
    print("Development FLV headers checked." if args.check_media else "Labels only. Media were not inspected.")


if __name__ == "__main__":
    main()
