"""Build leakage-checked vote manifests for the three audio-visual corpora."""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


CLASSES = {
    "crema_d": ("angry", "disgust", "fear", "happy", "neutral", "sad"),
    "ravdess": ("neutral", "calm", "happy", "sad", "angry", "fear", "disgust", "surprise", "none"),
    "msp_face": ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt", "other"),
}
SPLITS = ("train", "val", "test")
RAVDESS_ID = re.compile(r"01-01-\d{2}-\d{2}-\d{2}-\d{2}-(\d{2})")
MSP_ID = re.compile(r"(MSP-FACE_\d+)_[0-9]+")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def assign_groups(actors, split_sizes, seed):
    ordered = sorted(actors)
    random.Random(seed).shuffle(ordered)
    if len(ordered) != sum(split_sizes):
        raise ValueError(f"Expected {sum(split_sizes)} actors, found {len(ordered)}.")
    groups = {}
    first = 0
    for split, size in zip(SPLITS, split_sizes):
        groups.update((actor, split) for actor in ordered[first : first + size])
        first += size
    return groups


def index_media(folders, suffix):
    paths = {}
    for folder in folders:
        for file in sorted(folder.rglob(f"*{suffix}")):
            if file.stem in paths:
                raise ValueError(f"Multiple media files have clip ID {file.stem}.")
            paths[file.stem] = file
    return paths


def media_has_expected_header(path):
    with path.open("rb") as source:
        header = source.read(32)
    if path.suffix.lower() == ".flv":
        return len(header) == 32 and header.startswith(b"FLV")
    return len(header) == 32 and header[4:8] == b"ftyp"


def load_crema(root, media_dir, seed):
    media_dir = media_dir or root / "CREMA-D" / "VideoFlash"
    labels_dir = root / "CREMA-D数据集"
    audit_path = labels_dir / "CREMA-D_音画验收.csv"
    audit = {}
    for row in csv_rows(audit_path):
        clip = row["clip_id"]
        if clip in audit:
            raise ValueError(f"Duplicate CREMA-D audit row: {clip}")
        audit[clip] = row["audit_conclusion"]
    votes_path = labels_dir / "tabulatedVotes.csv"
    all_votes = {}
    for row in csv_rows(votes_path):
        if not row[""].startswith("3"):
            continue
        clip = row["fileName"]
        if clip in all_votes:
            raise ValueError(f"Duplicate CREMA-D audio-visual vote row: {clip}")
        votes = [int(row[label]) for label in "ADFHNS"]
        if sum(votes) != int(row["numResponses"]):
            raise ValueError(f"Inconsistent CREMA-D vote total for {clip}.")
        all_votes[clip] = votes
    if set(audit) != set(all_votes):
        raise ValueError("CREMA-D audit IDs and audio-visual voting IDs differ.")
    kept = {clip for clip, status in audit.items() if status in {"pass", "pass_quiet_speech"}}
    splits = assign_groups({clip.split("_")[0] for clip in kept}, (63, 14, 14), seed)
    records = [
        (clip, clip.split("_")[0], splits[clip.split("_")[0]], all_votes[clip], clip)
        for clip in kept
    ]
    return records, index_media([media_dir], ".flv"), Counter(audit[c] for c in audit.keys() - kept)


def load_ravdess(root, media_dir, seed):
    from openpyxl import load_workbook

    dataset = root / "RAVDESS数据集"
    media_dir = media_dir or dataset / "VideoSpeechAV"
    workbook = load_workbook(dataset / "pone.0196391.s008.xlsx", read_only=True, data_only=True)
    records = []
    try:
        rows = workbook["Speech_EmoCategory"].iter_rows(min_row=3, values_only=True)
        columns = {name: index for index, name in enumerate(next(rows))}
        for row in rows:
            if row[columns["Modality"]] != "AV" or row[columns["Channel"]] != "Speech":
                continue
            clip = Path(row[columns["Filename"]]).stem
            actor = f'{int(row[columns["ActorID"]]):02d}'
            match = RAVDESS_ID.fullmatch(clip)
            if not match or match[1] != actor:
                raise ValueError(f"Invalid RAVDESS clip ID and actor pair: {clip}, {actor}")
            responses = [row[columns[f"R{i}"]] for i in range(1, 11)]
            if any(type(code) is not int or not 1 <= code <= 9 for code in responses):
                raise ValueError(f"Invalid RAVDESS vote code for {clip}: {responses}")
            votes = Counter(responses)
            records.append((clip, actor, [votes[code] for code in range(1, 10)]))
    finally:
        workbook.close()
    if Counter(actor for _, actor, _ in records) != {f"{i:02d}": 60 for i in range(1, 25)}:
        raise ValueError("Expected 60 audio-visual Speech clips for each of the 24 RAVDESS actors.")
    actors = {actor for _, actor, _ in records}
    splits = assign_groups({a for a in actors if int(a) % 2}, (8, 2, 2), seed)
    splits.update(assign_groups({a for a in actors if int(a) % 2 == 0}, (8, 2, 2), seed))
    return (
        [(clip, actor, splits[actor], votes, clip) for clip, actor, votes in records],
        index_media([media_dir], ".mp4"),
        Counter(),
    )


def load_msp(root, media_dir, _seed):
    dataset = root / "MSP-Face数据集"
    repos = sorted(dataset.glob("MSP_Face-*/Labels"))
    if len(repos) != 1:
        raise ValueError(f"Expected one MSP-Face metadata checkout in {dataset}.")
    labels = repos[0]
    details = json.loads((labels / "label_details.json").read_text(encoding="utf-8"))
    consensus = json.loads((labels / "label_consensus.json").read_text(encoding="utf-8"))
    official_split = {"Train": "train", "Validation": "val", "Test": "test"}
    partitions = {}
    with (labels.parent / "Doc" / "Partitions.txt").open(encoding="utf-8-sig") as source:
        for line in source:
            split, filename = (field.strip() for field in line.split(";"))
            if filename in partitions:
                raise ValueError(f"Duplicate MSP-Face partition row: {filename}")
            partitions[filename] = official_split[split]
    if set(details) != set(consensus) or set(details) != set(partitions):
        raise ValueError("MSP-Face labels, consensus and official partition IDs differ.")
    with (labels.parent / "Doc" / "segments_data.txt").open(encoding="utf-8-sig") as table:
        intervals = {}
        for line in table:
            start, stop, filename = line.strip().split("\t")
            if filename in details:
                if filename in intervals or not 0 <= float(start) < float(stop):
                    raise ValueError(f"Invalid or duplicate MSP-Face time interval for {filename}.")
                intervals[filename] = (start, stop)
    if set(intervals) != set(details):
        raise ValueError("Some MSP-Face voting IDs lack an official time interval.")

    groups = defaultdict(set)
    records = []
    for filename, detail in details.items():
        split = partitions[filename]
        annotation, = consensus[filename]
        if split != official_split[annotation["Split_Set"]]:
            raise ValueError(f"Inconsistent MSP-Face split for {filename}.")
        speaker = str(annotation["SpkrID"])
        clip = Path(filename).stem
        match = MSP_ID.fullmatch(clip)
        if not match or not speaker:
            raise ValueError(f"Invalid MSP-Face clip ID and speaker pair: {clip}, {speaker}")
        source_id = match[1]
        groups[source_id].add(split)
        responses = [worker["EmoClass_Major"].strip().lower() for worker in detail["Workers"]]
        votes = Counter("other" if label.startswith("other-") else label for label in responses)
        unexpected = votes.keys() - set(CLASSES["msp_face"])
        if unexpected:
            raise ValueError(f"Invalid MSP-Face category for {clip}: {sorted(unexpected)}")
        records.append((clip, speaker, split, [votes[c] for c in CLASSES["msp_face"]], source_id))

    # Keep the stricter official holdout when one original video spans splits.
    priorities = {split: i for i, split in enumerate(SPLITS)}
    source_split = {source: max(splits, key=priorities.get) for source, splits in groups.items()}
    cleaned = [record for record in records if record[2] == source_split[record[4]]]
    excluded = Counter(record[4] for record in records if record[2] != source_split[record[4]])
    folders = [media_dir] if media_dir else [dataset / "clips", dataset / "pilot"]
    return cleaned, index_media(folders, ".mp4"), excluded


LOADERS = {"crema_d": load_crema, "ravdess": load_ravdess, "msp_face": load_msp}


def check_group_separation(manifest):
    for key in ("group_id", "source_id"):
        groups = defaultdict(set)
        for row in manifest:
            groups[row[key]].add(row["split"])
        overlap = sorted(group for group, splits in groups.items() if len(splits) > 1)
        if overlap:
            raise ValueError(f"{key} spans multiple partitions: {overlap}")


def write_manifest(root, dataset, output, media_dir, seed, allow_incomplete):
    classes = CLASSES[dataset]
    records, files, exclusions = LOADERS[dataset](root, media_dir, seed)
    if len({record[0] for record in records}) != len(records):
        raise ValueError(f"Duplicate clip ID in {dataset}.")
    manifest = []
    missing = Counter()
    for clip, group, split, votes, source in sorted(records):
        if len(votes) != len(classes) or min(votes) < 0 or sum(votes) == 0:
            raise ValueError(f"Invalid vote vector for {clip}: {votes}")
        media = files.get(clip)
        if media is None or not media_has_expected_header(media):
            missing[split] += 1
            continue
        try:
            relative_path = media.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError("--media-dir must be inside --root for portable manifests.") from exc
        manifest.append(
            {
                "dataset": dataset,
                "clip_id": clip,
                "path": relative_path,
                "group_id": group,
                "source_id": source,
                "split": split,
                "votes": votes,
            }
        )
    check_group_separation(manifest)

    metadata = {"dataset": dataset, "classes": list(classes), "split_seed": seed, "splits": {}}
    metadata["excluded_labels"] = dict(exclusions)
    problems = []
    for split in SPLITS:
        selected = [row for row in manifest if row["split"] == split]
        groups = sorted({row["group_id"] for row in selected})
        vote_counts = [sum(row["votes"][i] for row in selected) for i in range(len(classes))]
        majority = Counter(
            row["votes"].index(max(row["votes"])) for row in selected
            if row["votes"].count(max(row["votes"])) == 1
        )
        unseen_classes = [label for label, count in zip(classes, vote_counts) if not count]
        metadata["splits"][split] = {
            "clips": len(selected),
            "groups": groups,
            "missing_or_invalid_media": missing[split],
            "vote_counts": dict(zip(classes, vote_counts)),
            "unique_top_support": {label: majority[i] for i, label in enumerate(classes)},
        }
        message = f"{split}: {len(selected)} clips, {len(groups)} people, {missing[split]} missing/invalid media"
        print(message + (f", classes with no votes: {', '.join(unseen_classes)}" if unseen_classes else ""))
        if unseen_classes:
            problems.append(f"{split} has no votes for {', '.join(unseen_classes)}")
    if metadata["splits"]["train"]["clips"] < 512:
        problems.append("the training set has fewer than 512 clips")
    if dataset != "msp_face" and sum(missing.values()):
        problems.append(f"{sum(missing.values())} expected media files are missing or invalid")
    if problems and not allow_incomplete:
        raise ValueError("Training manifest cannot be written: " + "; ".join(problems))
    if not manifest:
        raise ValueError("No readable media matched the annotations.")

    metadata["ready_for_training"] = not problems
    metadata["training_readiness_problems"] = problems
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".json":
        payload = dict(metadata, samples=manifest)
        output.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    elif output.suffix == ".jsonl":
        output.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest),
            encoding="utf-8",
        )
        output.with_suffix(".meta.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        raise ValueError("--out must end in .json or .jsonl.")
    print(f"Wrote {len(manifest)} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--dataset", choices=tuple(CLASSES), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--media-dir", type=Path, help="Override the dataset media directory under --root.")
    parser.add_argument("--seed", type=int, default=13, help="Actor split seed for CREMA-D and RAVDESS.")
    parser.add_argument("--allow-incomplete", action="store_true", help="Prepare a local partial manifest for pipeline checks.")
    args = parser.parse_args()
    try:
        write_manifest(
            args.root.resolve(), args.dataset, args.out,
            args.media_dir.resolve() if args.media_dir else None,
            args.seed, args.allow_incomplete,
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
