"""Small audio-visual network and controlled voter-distribution objectives."""

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TARGETS = (
    "real", "hard", "smooth", "uniform", "prior", "matched", "matched_prior", "shuffle", "shuffle_max",
    "total-shrink", "fixed-shrink", "minority-shrink",
)
LOSSES = ("standard", "fixed", "adaptive")
ARCHITECTURES = ("mean", "aligned", "gated", "gated_shift", "audio_only", "visual_only", "cross_local", "cross_global")
POOLED_ARCHITECTURES = ("mean", "audio_only", "visual_only")
CROSS_ATTENTION_ARCHITECTURES = ("cross_local", "cross_global")
GATED_ARCHITECTURES = ("gated", "gated_shift", *CROSS_ATTENTION_ARCHITECTURES)


class FusionNet(nn.Module):
    def __init__(self, audio_dim, visual_dim, n_classes, width=64, architecture="mean"):
        super().__init__()
        self.architecture = architecture
        if architecture != "visual_only":
            self.audio = nn.Sequential(nn.Linear(audio_dim, width), nn.ReLU())
        if architecture != "audio_only":
            self.visual = nn.Sequential(nn.Linear(visual_dim, width), nn.ReLU())
        if architecture not in ("audio_only", "visual_only"):
            self.fusion = nn.Sequential(nn.Linear(width * 2, width), nn.ReLU())
        if architecture in GATED_ARCHITECTURES:
            self.time_score = nn.Linear(width, 1)
        if architecture in CROSS_ATTENTION_ARCHITECTURES:
            if width % 4:
                raise ValueError("Cross-attention width must be divisible by four.")
            self.audio_reads_visual = nn.MultiheadAttention(width, 4, batch_first=True)
            self.visual_reads_audio = nn.MultiheadAttention(width, 4, batch_first=True)
            self.audio_norm = nn.LayerNorm(width)
            self.visual_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, n_classes)

    def forward(self, audio, visual):
        if self.architecture == "audio_only":
            return self.head(self.audio(audio))
        if self.architecture == "visual_only":
            return self.head(self.visual(visual))
        a, v = self.audio(audio), self.visual(visual)
        if self.architecture == "gated_shift":
            v = v.roll(v.shape[1] // 2, dims=1)
        if self.architecture in CROSS_ATTENTION_ARCHITECTURES:
            # A short delay may move an expression into a neighbouring window.
            steps = torch.arange(a.shape[1], device=a.device)
            mask = (steps[:, None] - steps[None, :]).abs() > 1 if self.architecture == "cross_local" else None
            a_update, _ = self.audio_reads_visual(a, v, v, attn_mask=mask, need_weights=False)
            v_update, _ = self.visual_reads_audio(v, a, a, attn_mask=mask, need_weights=False)
            a, v = self.audio_norm(a + a_update), self.visual_norm(v + v_update)
        hidden = self.fusion(torch.cat((a, v), dim=-1))
        if self.architecture in GATED_ARCHITECTURES:
            hidden = hidden + a * v
            weight = self.time_score(hidden).softmax(dim=1)
            hidden = (hidden * weight).sum(dim=1)
        elif self.architecture == "aligned":
            hidden = hidden.mean(dim=1)
        return self.head(hidden)

    def reuse_fusion(self, source):
        for name, layer in self.named_children():
            if name == "head":
                continue
            prefix = name + "."
            layer.load_state_dict({
                key[len(prefix):]: value for key, value in source.items() if key.startswith(prefix)
            })
            layer.requires_grad_(False)


def vote_targets(counts, kind, *, epsilon, shrinkage, fixed_weight, swap_seed):
    votes = counts.sum(axis=1)
    labels = counts / votes[:, None]
    anchor = counts.argmax(axis=1)
    rows = np.arange(len(counts))
    classes = counts.shape[1]
    changed_from = rows.copy()
    exchangeable = 0
    eligible_for_shrinkage = 0
    prior_fallback_examples = 0

    if kind == "hard":
        labels = np.eye(classes)[anchor]
    elif kind == "uniform":
        labels = (1 - epsilon) * np.eye(classes)[anchor] + epsilon / classes
    elif kind in ("smooth", "matched"):
        anchor_mass = 1 - epsilon if kind == "smooth" else labels[rows, anchor]
        labels[:] = np.asarray((1 - anchor_mass) / (classes - 1)).reshape(-1, 1)
        labels[rows, anchor] = anchor_mass
    elif kind == "prior":
        for emotion in np.unique(anchor):
            group = anchor == emotion
            labels[group] = labels[group].mean(axis=0)
    elif kind in ("shuffle", "shuffle_max"):
        groups = defaultdict(list)
        for index, vector in enumerate(counts):
            highest = tuple(np.flatnonzero(vector == vector.max()))
            groups[(highest, tuple(sorted(vector)))].append(index)
        rng = np.random.default_rng(swap_seed)
        for group in groups.values():
            buckets = defaultdict(list)
            for index in group:
                buckets[tuple(counts[index])].append(index)
            if len(buckets) > 1:
                exchangeable += len(group)
            if kind == "shuffle":
                changed_from[group] = rng.permutation(group)
            elif len(buckets) > 1:
                sizes = [len(bucket) for bucket in buckets.values()]
                bucket_order = rng.permutation(len(buckets))
                vectors = list(buckets.values())
                order = np.concatenate([rng.permutation(vectors[i]) for i in bucket_order])
                # Rotating contiguous identical vectors by the largest bucket
                # leaves only the unavoidable collisions in an oversized bucket.
                changed_from[order] = np.roll(order, max(sizes))
                changed = np.any(counts[order] != counts[changed_from[order]], axis=1).sum()
                if changed != min(len(group), 2 * (len(group) - max(sizes))):
                    raise RuntimeError("Maximum-change shuffle did not reach its group bound.")
        permuted = counts[changed_from]
        if (
            not np.array_equal(counts.sum(axis=0), permuted.sum(axis=0))
            or not np.array_equal(
                counts == counts.max(axis=1, keepdims=True),
                permuted == permuted.max(axis=1, keepdims=True),
            )
            or not np.array_equal(np.sort(counts, axis=1), np.sort(permuted, axis=1))
        ):
            raise RuntimeError("Vote shuffling failed to preserve the required invariants.")
        labels = permuted / votes[:, None]
    elif kind in ("matched_prior", "total-shrink", "fixed-shrink", "minority-shrink"):
        raw = labels.copy()
        minority = votes - counts[rows, anchor]
        for emotion in np.unique(anchor):
            group = np.flatnonzero(anchor == emotion)
            if kind == "total-shrink":
                if len(group) < 2:
                    continue
                eligible_for_shrinkage += len(group)
                prior = (raw[group].sum(axis=0) - raw[group]) / (len(group) - 1)
                weight = votes[group] / (votes[group] + shrinkage)
                labels[group] = weight[:, None] * raw[group] + (1 - weight[:, None]) * prior
                continue
            group = group[minority[group] > 0]
            if len(group) < 2:
                if kind == "matched_prior" and len(group) == 1:
                    prior_fallback_examples += 1
                    labels[group] = (minority[group] / (votes[group] * (classes - 1)))[:, None]
                    labels[group, emotion] = raw[group, emotion]
                continue
            conditional = counts[group] / minority[group, None]
            conditional[:, emotion] = 0
            # Exclude the current clip to keep its own minority choices out of the prior.
            prior = (conditional.sum(axis=0) - conditional) / (len(group) - 1)
            if kind == "matched_prior":
                reduced = prior
            else:
                eligible_for_shrinkage += len(group)
                if kind == "fixed-shrink":
                    weight = np.full(len(group), fixed_weight)
                else:
                    weight = minority[group] / (minority[group] + shrinkage)
                reduced = weight[:, None] * conditional + (1 - weight[:, None]) * prior
            labels[group] = reduced * (minority[group] / votes[group])[:, None]
            labels[group, emotion] = raw[group, emotion]

    if not np.isfinite(labels).all() or (labels < -1e-8).any() or not np.allclose(labels.sum(axis=1), 1):
        raise RuntimeError("Training labels are not valid probability distributions.")
    unchanged = np.isclose(counts / votes[:, None], labels).all(axis=1)
    diagnostics = {
        "training_examples": len(counts),
        "exchangeable_examples": exchangeable,
        "changed_targets": int((~unchanged).sum()),
        "changed_top_classes": int((labels.argmax(axis=1) != anchor).sum()),
        "shrinkage_eligible_examples": eligible_for_shrinkage,
    }
    if kind == "matched_prior":
        diagnostics["prior_fallback_examples"] = prior_fallback_examples
    return labels.astype(np.float32), anchor, changed_from, diagnostics


def loss_weights(counts, targets, anchor, kind, kappa, minority_scale):
    rows = np.arange(len(counts))
    disagreement = 1 - targets[rows, anchor].astype(np.float64)
    if kind == "standard":
        return np.ones(len(counts), dtype=np.float32)
    beta = np.full(len(counts), kappa)
    if kind == "adaptive" and disagreement.sum() > 0:
        minority = counts.sum(axis=1) - counts[rows, anchor]
        g = minority / (minority + minority_scale)
        mean = np.average(g, weights=disagreement)
        if mean <= 0:
            raise ValueError("Adaptive weighting requires labels with minority votes.")
        beta = kappa * g / mean
        if not np.isclose(np.dot(beta, disagreement), kappa * disagreement.sum()):
            raise RuntimeError("Adaptive and fixed weights have different total weight.")
    return beta.astype(np.float32)


def distribution_terms(logits, targets, anchor):
    """Return each clip's majority Bernoulli and minority conditional terms."""
    index = anchor.unsqueeze(1)
    is_anchor = torch.arange(logits.shape[1], device=logits.device) == index
    other_logits = logits[~is_anchor].reshape(logits.shape[0], -1)
    other_targets = targets[~is_anchor].reshape(logits.shape[0], -1)
    target_majority = targets.gather(1, index).squeeze(1)
    majority_logit = logits.gather(1, index).squeeze(1) - other_logits.logsumexp(dim=1)
    binary = F.binary_cross_entropy_with_logits(majority_logit, target_majority, reduction="none")
    minority = -(other_targets * other_logits.log_softmax(dim=1)).sum(dim=1)
    return binary, minority


def training_loss(logits, targets, anchor, beta, kind):
    if kind == "standard":
        return -(targets * logits.log_softmax(dim=1)).sum(dim=1).mean()
    binary, minority = distribution_terms(logits, targets, anchor)
    return (binary + beta * minority).mean()
