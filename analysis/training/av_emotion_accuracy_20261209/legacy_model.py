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
ARCHITECTURES = ("mean", "aligned", "gated", "gated_shift", "audio_only", "visual_only",
                 "cross_local", "cross_global", "temporal_stats", "late_fusion", "class_gate",
                 "vote_mixture", "vote_residual")
POOLED_ARCHITECTURES = ("mean", "audio_only", "visual_only")
VOTE_FUSION_ARCHITECTURES = ("vote_mixture", "vote_residual")
CROSS_ATTENTION_ARCHITECTURES = ("cross_local", "cross_global", *VOTE_FUSION_ARCHITECTURES)
GATED_ARCHITECTURES = ("gated", "gated_shift", "class_gate", *CROSS_ATTENTION_ARCHITECTURES)


class FusionNet(nn.Module):
    def __init__(self, audio_dim, visual_dim, n_classes, width=64, architecture="mean", dropout=0.0):
        super().__init__()
        self.architecture = architecture
        if architecture != "visual_only":
            self.audio = nn.Sequential(nn.Linear(audio_dim, width), nn.ReLU())
        if architecture != "audio_only":
            self.visual = nn.Sequential(nn.Linear(visual_dim, width), nn.ReLU())
        if architecture not in ("audio_only", "visual_only"):
            self.fusion = nn.Sequential(nn.Linear(width * 2, width), nn.ReLU())
        if architecture in GATED_ARCHITECTURES:
            self.time_score = nn.Linear(width, n_classes if architecture == "class_gate" else 1)
        if architecture == "temporal_stats":
            self.statistics = nn.Sequential(nn.Linear(width * 3, width), nn.LayerNorm(width), nn.GELU())
        if architecture == "late_fusion":
            self.audio_pool = nn.Linear(width, 1)
            self.visual_pool = nn.Linear(width, 1)
            self.late_gate = nn.Linear(width * 2, 3)
        if architecture in CROSS_ATTENTION_ARCHITECTURES:
            if width % 4:
                raise ValueError("Cross-attention width must be divisible by four.")
            self.audio_reads_visual = nn.MultiheadAttention(width, 4, batch_first=True)
            self.visual_reads_audio = nn.MultiheadAttention(width, 4, batch_first=True)
            self.audio_norm = nn.LayerNorm(width)
            self.visual_norm = nn.LayerNorm(width)
        if architecture in VOTE_FUSION_ARCHITECTURES:
            self.audio_vote_head = nn.Linear(width, n_classes)
            self.visual_vote_head = nn.Linear(width, n_classes)
            self.vote_gate = nn.Linear(width, 1)
            nn.init.zeros_(self.vote_gate.weight)
            nn.init.zeros_(self.vote_gate.bias)
        if architecture != "vote_mixture":
            self.head = nn.Linear(width, n_classes)
        if architecture == "vote_residual":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        self.dropout = nn.Dropout(dropout)

    def represent(self, audio, visual):
        if self.architecture == "audio_only":
            return self.dropout(self.audio(audio))
        if self.architecture == "visual_only":
            return self.dropout(self.visual(visual))
        return self.fuse(self.audio(audio), self.visual(visual))

    def fuse(self, a, v):
        if self.architecture == "gated_shift":
            v = v.roll(v.shape[1] // 2, dims=1)
        if self.architecture in CROSS_ATTENTION_ARCHITECTURES:
            # A short delay may move an expression into a neighbouring window.
            steps = torch.arange(a.shape[1], device=a.device)
            mask = (steps[:, None] - steps[None, :]).abs() > 1 if self.architecture != "cross_global" else None
            a_update, _ = self.audio_reads_visual(a, v, v, attn_mask=mask, need_weights=False)
            v_update, _ = self.visual_reads_audio(v, a, a, attn_mask=mask, need_weights=False)
            a, v = self.audio_norm(a + a_update), self.visual_norm(v + v_update)
        if self.architecture == "late_fusion":
            a = (a * self.audio_pool(a).softmax(dim=1)).sum(dim=1)
            v = (v * self.visual_pool(v).softmax(dim=1)).sum(dim=1)
            joint = torch.cat((a, v), dim=-1)
            coefficients = self.late_gate(joint).softmax(dim=1).unsqueeze(-1)
            streams = torch.stack((a, v, self.fusion(joint) + a * v), dim=1)
            return self.dropout((coefficients * streams).sum(dim=1))
        hidden = self.fusion(torch.cat((a, v), dim=-1))
        if self.architecture in GATED_ARCHITECTURES:
            hidden = hidden + a * v
            weight = self.time_score(hidden).softmax(dim=1)
            if self.architecture == "class_gate":
                hidden = torch.einsum("btw,btc->bcw", hidden, weight)
            else:
                hidden = (hidden * weight).sum(dim=1)
        elif self.architecture == "aligned":
            hidden = hidden.mean(dim=1)
        elif self.architecture == "temporal_stats":
            hidden = hidden + a * v
            mean = hidden.mean(dim=1)
            peak = hidden.amax(dim=1)
            variance = (hidden - mean.unsqueeze(1)).square().mean(dim=1)
            hidden = self.statistics(torch.cat((mean, peak, (variance + 1e-6).sqrt()), dim=-1))
        return self.dropout(hidden)

    def forward(self, audio, visual):
        if self.architecture in VOTE_FUSION_ARCHITECTURES:
            return self.vote_predictions(audio, visual)[0]
        return self.classify(self.represent(audio, visual))

    def vote_predictions(self, audio, visual):
        a, v = self.audio(audio), self.visual(visual)
        audio_scores = self.audio_vote_head(self.dropout(a.mean(dim=1)))
        visual_scores = self.visual_vote_head(self.dropout(v.mean(dim=1)))
        joint = self.fuse(a, v)
        gate = self.vote_gate(joint)
        base = torch.logaddexp(
            F.logsigmoid(gate) + audio_scores.log_softmax(dim=1),
            F.logsigmoid(-gate) + visual_scores.log_softmax(dim=1),
        )
        if self.architecture == "vote_residual":
            base = base + self.head(joint)
        return base, audio_scores, visual_scores

    def classify(self, embedding):
        if self.architecture == "class_gate":
            return torch.einsum("bcw,cw->bc", embedding, self.head.weight) + self.head.bias
        return self.head(embedding)

    def reuse_fusion(self, source, freeze=True):
        for name, layer in self.named_children():
            if self.is_output_layer(name):
                continue
            prefix = name + "."
            layer.load_state_dict({
                key[len(prefix):]: value for key, value in source.items() if key.startswith(prefix)
            })
            layer.requires_grad_(not freeze)

    def is_output_layer(self, name):
        return name in ("head", "audio_vote_head", "visual_vote_head") or (
            name == "time_score" and self.architecture == "class_gate"
        )

    def freeze_fusion(self):
        for name, layer in self.named_children():
            if not self.is_output_layer(name):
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


def vote_pairwise_loss(logits, targets):
    """Rank emotion pairs in the order supported by their vote proportions."""
    left, right = torch.triu_indices(logits.shape[1], logits.shape[1], offset=1, device=logits.device)
    vote_gap = targets[:, left] - targets[:, right]
    logit_gap = logits[:, left] - logits[:, right]
    pair_weights = vote_gap.abs()
    pair_losses = pair_weights * F.softplus(-vote_gap.sign() * logit_gap)
    return (pair_losses.sum(dim=1) / pair_weights.sum(dim=1).clamp_min(1e-8)).mean()


def backward_minority_gradient(logits, targets, anchor, beta, parameters, match_norm=False):
    """Project the minority gradient or match the projection's norm."""
    majority, minority = distribution_terms(logits, targets, anchor)
    majority = majority.mean()
    minority = (beta * minority).mean()
    majority_grad = torch.autograd.grad(majority, parameters, retain_graph=True)
    minority_grad = torch.autograd.grad(minority, parameters)
    dot = torch.stack([(a * b).sum() for a, b in zip(majority_grad, minority_grad)]).sum()
    norm_squared = torch.stack([a.square().sum() for a in majority_grad]).sum()
    floor = torch.finfo(dot.dtype).tiny
    negative_dot = dot.clamp(max=0)
    projection = negative_dot / norm_squared.clamp_min(floor)
    scale = 1.0
    if match_norm:
        minority_norm_squared = torch.stack([b.square().sum() for b in minority_grad]).sum()
        removed_fraction = projection * negative_dot / minority_norm_squared.clamp_min(floor)
        scale = (1 - removed_fraction.clamp(0, 1)).sqrt()
        projection = 0.0
    for parameter, a, b in zip(parameters, majority_grad, minority_grad):
        parameter.grad = a + scale * b - projection * a
    return majority.detach() + minority.detach(), dot < 0
