"""Frozen data and prediction contracts for the CREMA-D alignment experiment."""

import csv
import hashlib
import json
import os
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad"]
SPLITS = ("train", "val", "test")
ASSET_DIR = Path("runs/accuracy_relay_20261210_beit_teacher_cv")
SUFFIX_PILOT = Path("runs/accuracy_relay_20261210_beit_suffix")
SUFFIX_REFIT = Path("runs/accuracy_relay_20261210_beit_suffix_refit77")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(partial(source.read, 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_manifest(path):
    manifest = read_json(path)
    if manifest["dataset"] != "crema_d" or manifest["classes"] != CLASSES:
        raise ValueError("Expected the unchanged CREMA-D six-class audience-vote manifest.")
    split_rows = defaultdict(list)
    actors = {}
    seen = set()
    for row in manifest["samples"]:
        clip, split, actor = row["clip_id"], row["split"], str(row["group_id"])
        if (not clip or Path(clip).name != clip or clip in seen or split not in SPLITS
                or (actor in actors and actors[actor] != split)):
            raise ValueError(f"Invalid or overlapping split, actor, or clip: {clip}")
        votes = np.asarray(row["votes"])
        if votes.shape != (len(CLASSES),) or votes.dtype.kind not in "iu" or np.any(votes < 0) or votes.sum() < 1:
            raise ValueError(f"Invalid audience votes: {clip}")
        actors[actor] = split
        seen.add(clip)
        split_rows[split].append(row)
    if any(not split_rows[split] for split in SPLITS):
        raise ValueError("Each frozen split must contain clips.")
    return {split: sorted(split_rows[split], key=lambda row: row["clip_id"]) for split in SPLITS}


def load_folds(root, train_rows):
    config = root / ASSET_DIR / "protocol.json"
    folds = [set(map(str, fold)) for fold in read_json(config)["fold_actors"]]
    actors = {str(row["group_id"]) for row in train_rows}
    if len(folds) < 2 or not all(folds) or set.union(*folds) != actors or sum(map(len, folds)) != len(actors):
        raise ValueError("Archived folds must cover each training actor exactly once.")
    return config, folds


def reference_paths(root, reference, phase):
    pilot = root / SUFFIX_PILOT
    refit = root / SUFFIX_REFIT
    if phase == "develop":
        selection = pilot / "locked_selection.json"
        recipe = pilot / "protocol.json"
        source_id = int(read_json(recipe)["source_recipe"]["id"])
        selected_id = int(read_json(selection)["id"])
        val = pilot / ("baseline_validation.csv" if reference == "frozen" else f"val_{selected_id:02d}.csv")
        return [root / ASSET_DIR / f"oof_{source_id:02d}.csv", val, selection, recipe]
    return refit / ("test_baseline.csv" if reference == "frozen" else "test_locked.csv")


def load_predictions(path, rows):
    table = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["clip_id"]
            if key in table:
                raise ValueError(f"{path}: duplicate prediction for {key}")
            table[key] = row
    if set(table) != {row["clip_id"] for row in rows}:
        raise ValueError(f"{path}: predictions do not cover exactly the requested split.")
    p = []
    for row in rows:
        source = table[row["clip_id"]]
        if (str(source["speaker_id"]) != str(row["group_id"])
                or not np.array_equal(json.loads(source["vote_counts"]), row["votes"])):
            raise ValueError(f"{path}: speaker or vote mismatch for {row['clip_id']}")
        p.append(json.loads(source["probabilities"]))
    p = np.asarray(p, dtype=np.float32)
    if (p.shape != (len(rows), len(CLASSES)) or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5)):
        raise ValueError(f"{path}: invalid prediction distribution.")
    return p / p.sum(axis=1, keepdims=True)


def save_predictions(path, rows, probabilities):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clip_id", "speaker_id", "vote_counts", "probabilities"])
        for row, prob in zip(rows, probabilities, strict=True):
            writer.writerow([row["clip_id"], row["group_id"], json.dumps(row["votes"]), json.dumps(prob.tolist())])


def votes(rows):
    return np.asarray([row["votes"] for row in rows], dtype=np.float32)


def read_cache(root, rows):
    items = {}
    missing = [row["clip_id"] for row in rows if not (root / f"{row['clip_id']}.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"Cache is missing {len(missing)} required clips, first: {missing[:5]}")
    for row in rows:
        clip = row["clip_id"]
        with np.load(root / f"{clip}.npz", allow_pickle=False) as data:
            a, v = data["audio"], data["video"]
            ta, tv = data["audio_time"], data["video_time"]
            face = data["face_valid"]
            if (a.ndim != 2 or v.ndim != 2 or len(a) == 0 or len(v) == 0
                    or ta.shape != (len(a),) or tv.shape != (len(v),) or face.shape != tv.shape
                    or face.dtype != np.bool_ or np.any(np.diff(ta) <= 0) or np.any(np.diff(tv) <= 0)
                    or not all(np.isfinite(arr).all() for arr in (a, v, ta, tv))):
                raise ValueError(f"Malformed temporal cache: {clip}")
            items[clip] = tuple(torch.from_numpy(x) for x in (a, v, ta, tv, face))
    return items


def quality_features(items, rows):
    features = []
    for row in rows:
        a, v, ta, tv, seen = items[row["clip_id"]]
        valid_pairs = seen[1:] & seen[:-1]
        if valid_pairs.any():
            delta = v[1:, :52].float().sub(v[:-1, :52].float()).abs()
            motion = delta[valid_pairs].mean().item()
        else:
            motion = 0.0
        overlap = (min(ta[-1], tv[-1]) - max(ta[0], tv[0])).clamp_min(0)
        duration = (max(ta[-1], tv[-1]) - min(ta[0], tv[0])).clamp_min(1e-3)
        features.append([seen.float().mean().item(), motion, (overlap / duration).item(),
                         duration.item(), a[:, -1].float().mean().item()])
    return np.asarray(features, dtype=np.float32)


class ClipDataset(Dataset):
    def __init__(self, rows, items):
        self.rows, self.items = rows, items

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return (*self.items[row["clip_id"]], torch.tensor(row["votes"], dtype=torch.float32), row["clip_id"])


def collate(samples):
    audios, videos, audio_times, video_times, faces, counts, clips = zip(*samples)
    batch = len(samples)
    n_audio, n_video = max(map(len, audios)), max(map(len, videos))
    audio = torch.zeros(batch, n_audio, audios[0].shape[1], dtype=torch.float32)
    video = torch.zeros(batch, n_video, videos[0].shape[1], dtype=torch.float32)
    ta, tv = torch.zeros(batch, n_audio), torch.zeros(batch, n_video)
    ma, mv = torch.zeros_like(ta, dtype=torch.bool), torch.zeros_like(tv, dtype=torch.bool)
    face = torch.zeros_like(mv)
    for i, (a, v, at, vt, detected) in enumerate(zip(audios, videos, audio_times, video_times, faces)):
        la, lv = len(a), len(v)
        audio[i, :la], video[i, :lv] = a, v
        ta[i, :la], tv[i, :lv] = at, vt
        ma[i, :la], mv[i, :lv], face[i, :lv] = True, True, detected
    return (audio, video, ta, tv, ma, mv, face), torch.stack(counts), clips


def make_loader(rows, items, batch_size, seed, train):
    return DataLoader(ClipDataset(rows, items), batch_size=batch_size, shuffle=train, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


