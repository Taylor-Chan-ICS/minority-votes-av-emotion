"""Fit a clip-local six-class residual using aligned bursts of vocal and facial activity."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from temporal_alignment_20261210.data import (
    CLASSES, file_hash, load_predictions, read_json, read_manifest,
    reference_paths, save_predictions, votes, write_json,
)
from temporal_alignment_20261210.evaluate import paired_stats, score


STREAMS = (
    ("crema_beit_emotion_large", "visual_seq"),
    ("crema_hubert_superb", "audio_seq"),
    ("crema_odyssey_categorical", "audio_seq"),
)
MODES = ("confidence", "mean", "event")
STRENGTHS = (0.25, 0.5, 1.0)
BINS = 12


def fingerprint(cache, temporal, manifest):
    meta = temporal / "extractor.json"
    settings = read_json(meta)
    if settings["manifest"] != manifest or settings["cache_version"] != 1:
        raise ValueError("Temporal cache uses another manifest or feature version.")
    teacher_meta = {
        str(path.relative_to(cache)): file_hash(path)
        for folder, _ in STREAMS
        for path in sorted((cache / folder).glob("*.json"))
    }
    return dict(temporal=file_hash(meta), teacher_metadata=teacher_meta)


def align(data, times, valid, start, end):
    """Average observations in physical-time bins and retain empty-bin masks."""
    index = np.clip(((times - start) / (end - start) * BINS).astype(int), 0, BINS - 1)
    pooled = np.zeros((BINS, data.shape[1]), dtype=np.float32)
    np.add.at(pooled, index[valid], data[valid])
    count = np.bincount(index[valid], minlength=BINS)
    return pooled / np.maximum(count[:, None], 1).astype(np.float32), count > 0


def read_features(rows, cache, temporal):
    local_audio, local_video, audio_masks, face_masks = [], [], [], []
    summaries = [[] for _ in STREAMS]
    for row in rows:
        clip = row["clip_id"]
        path = temporal / f"{clip}.npz"
        with np.load(path, allow_pickle=False) as source:
            a = source["audio"].astype(np.float32)
            v = source["video"].astype(np.float32)
            ta, tv, found = (source[x] for x in ("audio_time", "video_time", "face_valid"))
        if (a.ndim != 2 or v.ndim != 2 or v.shape[1] != 105 or a.shape[1] < 2
                or not len(a) or not len(v) or ta.shape != (len(a),) or tv.shape != (len(v),)
                or found.shape != tv.shape or found.dtype != np.bool_
                or np.any(np.diff(ta) <= 0) or np.any(np.diff(tv) <= 0)
                or not all(np.isfinite(x).all() for x in (a, v, ta, tv))):
            raise ValueError(f"Malformed temporal features: {path}")
        start, end = min(ta[0], tv[0]), max(ta[-1], tv[-1])
        end = max(start + 1e-4, end)
        a, ma = align(a, ta, np.ones_like(ta, dtype=bool), start, end)
        v, mv = align(v, tv, found, start, end)
        local_audio.append(a)
        local_video.append(v)
        audio_masks.append(ma)
        face_masks.append(mv)
        for (folder, key), summary in zip(STREAMS, summaries, strict=True):
            teacher_path = cache / folder / f"{clip}.npz"
            with np.load(teacher_path, allow_pickle=False) as source:
                features = source[key].astype(np.float32)
            if (features.ndim != 2 or not all(features.shape)
                    or not np.isfinite(features).all()):
                raise ValueError(f"Malformed teacher features: {teacher_path}")
            summary.append(features.mean(axis=0))
    return tuple(torch.from_numpy(np.stack(part)) for part in
                 (local_audio, local_video, audio_masks, face_masks, *summaries))


def standardizers(features):
    """Fit channel statistics on training actors and exclude missing time bins."""
    audio, video, ma, mv, *teachers = features
    a = audio[ma]
    v = video[mv] if bool(mv.any()) else video.new_zeros((1, video.shape[-1]))
    stats = []
    for x in (a, v, *teachers):
        scale = x.std(dim=0, unbiased=False)
        floor = max(float(scale.median()) * 0.05, 1e-4)
        stats.append((x.mean(dim=0), scale.clamp_min(floor)))
    return stats


def normalize(x, stats):
    mean, scale = (value.to(x.device) for value in stats)
    return ((x - mean) / scale).clamp(-8, 8)


def masked_pool(value, mask, log_weight):
    weight = log_weight.exp() * mask
    return (value * weight.unsqueeze(-1)).sum(1) / weight.sum(1, keepdim=True).clamp_min(1e-8)


def salience(x, mask):
    count = mask.sum(1, keepdim=True).clamp_min(1)
    mean = (x * mask).sum(1, keepdim=True) / count
    value = (x - mean) * mask
    return (value / ((value.square().sum(1, keepdim=True) / count) + 1e-6).sqrt()).clamp(-2, 2)


def projection(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.GELU())


class Residual(nn.Module):
    def __init__(self, mode, dimensions):
        super().__init__()
        self.mode = mode
        if mode != "confidence":
            self.audio = projection(dimensions[0], 32)
            self.video = projection(dimensions[1], 32)
            self.joint = projection(128, 32)
            self.teacher = nn.ModuleList(projection(d, 48) for d in dimensions[2:])
            width = 12 + 96 + 48 * len(self.teacher)
        else:
            width = 12
        self.head = nn.Sequential(projection(width, 96), nn.Dropout(0.2), nn.Linear(96, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, baseline, features, stats):
        baseline_log = baseline.clamp_min(1e-12).log()
        inputs = [baseline, baseline_log.clamp_min(-10)]
        if self.mode != "confidence":
            audio, video, ma, mv, *teacher_features = features
            a = self.audio(normalize(audio, stats[0]))
            v = self.video(normalize(video, stats[1]))
            joint = self.joint(torch.cat((a, v, a * v, (a - v).abs()), dim=-1))
            energy = salience(audio[:, :, -1], ma)
            motion = salience(video[:, :, 52:104].abs().mean(-1), mv)
            if self.mode == "mean":
                energy, motion = torch.zeros_like(energy), torch.zeros_like(motion)
            joint_weight = (energy + motion + energy.relu() * motion.relu()) * 0.5
            inputs += [masked_pool(a, ma, energy), masked_pool(v, mv, motion),
                       masked_pool(joint, ma & mv, joint_weight)]
            inputs += [layer(normalize(x, statistic)) for layer, x, statistic in
                       zip(self.teacher, teacher_features, stats[2:], strict=True)]
        delta = self.head(torch.cat(inputs, dim=1))
        return baseline_log, delta - delta.mean(1, keepdim=True)


def slices(features, index, device):
    return tuple(x[index].to(device) for x in features)


def predict(model, base, feature, stats, device, batch_size):
    model.eval()
    deltas = []
    with torch.inference_mode():
        for index in torch.arange(len(base)).split(batch_size):
            _, delta = model(base[index].to(device), slices(feature, index, device), stats)
            deltas.append(delta.cpu())
    return torch.cat(deltas)


def apply_delta(base, delta, strength):
    return (base.clamp_min(1e-12).log() + strength * delta).softmax(dim=1).numpy()


def bundle(path, checkpoint):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def fit(args, mode, seed, base, feature, stats, train_counts, val_base, val_feature, val_counts):
    torch.manual_seed(seed)
    dims = tuple(feature[i].shape[-1] for i in (0, 1, *range(4, len(feature))))
    model = Residual(mode, dims).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    rng = torch.Generator().manual_seed(seed)
    target = torch.from_numpy(train_counts)
    unique = (target == target.max(1, keepdim=True).values).sum(1) == 1
    majority = F.one_hot(target.argmax(dim=1), 6).float()
    target = target / target.sum(1, keepdim=True)
    target = torch.where(unique[:, None], target * (1 - args.hard_mix) + majority * args.hard_mix, target)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(base), generator=rng).split(args.batch_size):
            logits, delta = model(base[index].to(args.device), slices(feature, index, args.device), stats)
            target_batch = target[index].to(args.device)
            ce = -(target_batch * (logits + delta).log_softmax(1)).sum(1).mean()
            loss = ce + 0.0125 * delta.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(ce.detach()) * len(index)
        if not np.isfinite(total):
            raise FloatingPointError(f"Nonfinite training loss in {mode}: {epoch}")
        delta = predict(model, val_base, val_feature, stats, args.device, args.batch_size)
        summaries = {str(s): score(apply_delta(val_base, delta, s), val_counts) for s in STRENGTHS}
        history.append(dict(epoch=epoch, train_ce=total/len(base), val=summaries))
        # Take all three seeds at their soft-distribution optimum. Accuracy is used
        # only to select the final combination, strength and baseline eligibility.
        ce = summaries["0.5"]["ce"]
        if best is None or ce < best["ce"]:
            best = dict(ce=ce, epoch=epoch, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        delta=delta)
    return best, history, dims


def code_hashes():
    base = Path(__file__).resolve().parent.parent
    paths = [Path(__file__).resolve(), base / "temporal_alignment_20261210/data.py",
             base / "temporal_alignment_20261210/evaluate.py"]
    return {str(path.relative_to(base)): file_hash(path) for path in paths}


def develop(args, splits, metadata, manifest_sha):
    out = args.out
    if (out / "locked.json").exists():
        raise FileExistsError("Development is already locked. Use a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    source_paths = reference_paths(args.root, "suffix", "develop")
    train_rows, val_rows = splits["train"], splits["val"]
    train_base = torch.from_numpy(load_predictions(source_paths[0], train_rows))
    val_base = torch.from_numpy(load_predictions(source_paths[1], val_rows))
    train_counts, val_counts = votes(train_rows), votes(val_rows)
    print(f"Reading {len(train_rows)} train clips and {len(val_rows)} validation clips", flush=True)
    feature = read_features(train_rows, args.cache, args.temporal)
    val_feature = read_features(val_rows, args.cache, args.temporal)
    stats = standardizers(feature)
    records = [dict(mode="baseline", metrics=score(val_base.numpy(), val_counts))]
    paths = {}
    probabilities = {("baseline", None): val_base.numpy()}
    for mode in MODES:
        states, deltas, histories = [], [], {}
        for seed in args.seeds:
            best, history, dims = fit(args, mode, seed, train_base, feature, stats, train_counts,
                                      val_base, val_feature, val_counts)
            states.append(best["state"])
            deltas.append(best["delta"])
            histories[str(seed)] = history
            print(f"{mode} seed {seed} epoch {best['epoch']} validation CE {best['ce']:.5f}", flush=True)
        path = out / f"{mode}.pt"
        bundle(path, dict(mode=mode, dimensions=dims, states=states, stats=stats))
        paths[path.name] = file_hash(path)
        write_json(out / f"{mode}_history.json", histories)
        delta = torch.stack(deltas).mean(dim=0)
        for strength in STRENGTHS:
            p = apply_delta(val_base, delta, strength)
            probabilities[(mode, strength)] = p
            records.append(dict(mode=mode, strength=strength, metrics=score(p, val_counts)))
    winner = max(records, key=lambda row: (row["metrics"]["correct"], -row["metrics"]["ce"]))
    actors = [r["group_id"] for r in val_rows]
    p = probabilities[(winner["mode"], winner.get("strength"))]
    save_predictions(out / "validation_selected.csv", val_rows, p)
    write_json(out / "development_results.json", dict(candidates=records, selected=winner,
               paired=paired_stats(val_base.numpy(), p, val_counts, actors)))
    # No test predictions or test feature files have been opened in development.
    write_json(out / "locked.json", dict(classes=CLASSES, winner=winner, assets=metadata, states=paths,
               manifest_sha256=manifest_sha, source_sha256={str(p.relative_to(args.root)): file_hash(p) for p in source_paths},
               code=code_hashes(), seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size,
               device=str(args.device), torch_version=str(torch.__version__), hard_mix=args.hard_mix,
               selection="Validation unique majority correct count, then full vote CE"))
    print("LOCKED", json.dumps(winner), flush=True)


def test(args, splits, metadata, manifest_sha):
    out = args.out
    lock = read_json(out / "locked.json")
    if ((out / "test_results.json").exists()):
        print(f"Already evaluated: {out / 'test_results.json'}", flush=True)
        return
    if (lock["classes"] != CLASSES or lock["manifest_sha256"] != manifest_sha
            or lock["assets"] != metadata or lock["code"] != code_hashes()
            or lock["torch_version"] != str(torch.__version__) or lock["device"] != str(args.device)
            or any(file_hash(args.root / p) != sha for p, sha in lock["source_sha256"].items())
            or any(file_hash(out / p) != sha for p, sha in lock["states"].items())):
        raise ValueError("Execution inputs differ from the development lock.")
    rows = splits["test"]
    test_path = reference_paths(args.root, "suffix", "test")
    base = torch.from_numpy(load_predictions(test_path, rows))
    counts = votes(rows)
    winner = lock["winner"]
    selected = base.numpy()
    # If the baseline wins, evaluate a fixed-strength control for each mode as diagnostics.
    strength = winner.get("strength", 0.5)
    feature = read_features(rows, args.cache, args.temporal)
    diagnostics = {}
    for mode in MODES:
        checkpoint = torch.load(out / f"{mode}.pt", map_location="cpu", weights_only=True)
        deltas = []
        for state in checkpoint["states"]:
            model = Residual(checkpoint["mode"], checkpoint["dimensions"]).to(args.device)
            model.load_state_dict(state)
            deltas.append(predict(model, base, feature, checkpoint["stats"], args.device, lock["batch_size"]))
        result = apply_delta(base, torch.stack(deltas).mean(0), strength)
        diagnostics[mode] = score(result, counts)
        if mode == winner["mode"]:
            selected = result
    save_predictions(out / "test_selected.csv", rows, selected)
    metrics = dict(locked_choice=winner, baseline=score(base.numpy(), counts), selected=score(selected, counts),
                   diagnostic_strength=strength, diagnostics=diagnostics, reference_sha256=file_hash(test_path),
                   paired=paired_stats(base.numpy(), selected, counts, [r["group_id"] for r in rows]),
                   note="Reused historical test split. Residual trained on frozen teacher OOF probabilities. "
                        "Baseline validation and test predictions instead use the existing adapted teacher.")
    write_json(out / "test_results.json", metrics)
    print("TEST", json.dumps(metrics["selected"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "test"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=Path("manifests/crema_d.json"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--temporal", type=Path, default=Path("cache/crema_temporal_alignment_20261210"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 37, 71])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hard-mix", type=float, default=0.30)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 0 <= args.hard_mix <= 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Invalid training plan.")
    torch.set_num_threads(2)
    args.root = args.root.resolve()
    for name in ("manifest", "cache", "temporal", "out"):
        setattr(args, name, args.root / getattr(args, name))
    splits = read_manifest(args.manifest)
    manifest_sha = file_hash(args.manifest)
    metadata = fingerprint(args.cache, args.temporal, manifest_sha)
    action = develop if args.phase == "develop" else test
    action(args, splits, metadata, manifest_sha)


if __name__ == "__main__":
    main()
