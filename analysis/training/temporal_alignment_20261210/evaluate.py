"""Six-class metrics and an out-of-fold, mass-preserving Top-2 correction."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def score(p, counts):
    q = counts / counts.sum(axis=1, keepdims=True)
    label, predicted = counts.argmax(axis=1), p.argmax(axis=1)
    unique = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1
    correct = int((unique & (predicted == label)).sum())
    n = int(unique.sum())
    if not n:
        raise ValueError("Evaluation requires at least one clip with a unique winning class.")
    true_support = np.bincount(label[unique], minlength=6)
    pred_support = np.bincount(predicted[unique], minlength=6)
    hits = np.bincount(label[unique & (label == predicted)], minlength=6)
    f1 = 2 * hits / np.maximum(true_support + pred_support, 1)
    no_anchor = 1 - np.eye(6, dtype=np.float32)[label]
    minority_mass = (q * no_anchor).sum(axis=1)
    has_minority = minority_mass > 0
    minority_truth = (q * no_anchor) / np.maximum(minority_mass[:, None], 1e-12)
    minority_p = p * no_anchor
    minority_p /= np.maximum(minority_p.sum(axis=1, keepdims=True), 1e-12)
    minority_ce = -(minority_truth * np.log(minority_p.clip(1e-12))).sum(axis=1)
    return dict(correct=correct, n=n, total=len(q), accuracy=correct/n,
                macro_f1=float(f1[true_support > 0].mean()),
                ce=float(-(q*np.log(p.clip(1e-12))).sum(axis=1).mean()),
                brier=float(np.square(p-q).sum(axis=1).mean()), minority_clips=int(has_minority.sum()),
                minority_ce=float(minority_ce[has_minority].mean()) if has_minority.any() else None)


def paired_stats(base, candidate, counts, actors):
    gold = counts.argmax(axis=1)
    ordered = np.sort(counts, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    h0, h1 = base.argmax(axis=1) == gold, candidate.argmax(axis=1) == gold
    actors = np.asarray(actors)

    def subset(mask):
        fixed, regressed = int((mask & ~h0 & h1).sum()), int((mask & h0 & ~h1).sum())
        return dict(n=int(mask.sum()), baseline_correct=int((mask & h0).sum()),
                    candidate_correct=int((mask & h1).sum()), fixed=fixed, regressed=regressed,
                    net=fixed-regressed)

    counts_per_actor = {str(actor): subset((actors == actor) & (gap > 0)) for actor in np.unique(actors)}
    values = np.array([(a["n"], a["net"]) for a in counts_per_actor.values() if a["n"] > 0])
    rng = np.random.default_rng(2107)
    sampled = values[rng.integers(len(values), size=(3000, len(values)))].sum(axis=1)
    intervals = np.quantile(sampled[:, 1] / sampled[:, 0], [0.025, 0.975]).tolist()
    return dict(all=subset(gap > 0), one_vote=subset(gap == 1), two_votes=subset(gap == 2),
                three_plus=subset(gap >= 3), actors=counts_per_actor, bootstrap_accuracy_delta_95=intervals)


def top2_features(base, branch, quality):
    # Stable ordering matches argmax when two probabilities are bitwise equal.
    pair = np.argsort(-base, kind="stable", axis=1)[:, :2]
    inds = np.arange(len(base))[:, None]
    selected_base = base[inds, pair]
    selected_branch = branch[inds, pair]
    base_log = np.log(selected_base.clip(1e-8))
    branch_log = np.log(selected_branch.clip(1e-8))
    x = np.concatenate([np.eye(6, dtype=np.float32)[pair].reshape(len(base), 12),
                        base, branch, branch_log, quality], axis=1)
    return pair, x.astype(np.float32), (base_log[:, 0] - base_log[:, 1]).astype(np.float32)


class PairCorrection(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dimensions, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(x).squeeze(1)


def train_pair(base, branch, quality, counts, seed=37):
    pair, inputs, odds = top2_features(base, branch, quality)
    pair_votes = counts[np.arange(len(counts))[:, None], pair]
    pair_mass = pair_votes.sum(axis=1)
    use = pair_mass > 0
    if not use.any():
        raise ValueError("No OOF candidates contain audience votes.")
    mean, scale = inputs[use].mean(axis=0), inputs[use].std(axis=0).clip(0.025)
    x = torch.from_numpy((inputs[use]-mean)/scale).clamp(-12, 12)
    target = torch.from_numpy(pair_votes[use, 0]/pair_mass[use])
    offset = torch.from_numpy(odds[use])
    vote_mass = torch.from_numpy(pair_mass[use] / counts[use].sum(axis=1))

    torch.manual_seed(seed)
    model = PairCorrection(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(16):
        for index in torch.randperm(len(x), generator=generator).split(128):
            losses = F.binary_cross_entropy_with_logits(offset[index] + model(x[index]), target[index], reduction="none")
            weights = vote_mass[index]
            loss = (losses * weights).sum() / weights.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return dict(state=model.state_dict(), mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                fit_rows=int(use.sum()), skipped_zero_pair_share=int((~use).sum()))


@torch.inference_mode()
def correction(base, branch, quality, fitted):
    pair, inputs, odds = top2_features(base, branch, quality)
    model = PairCorrection(inputs.shape[1])
    model.load_state_dict(fitted["state"])
    model.eval()
    x = ((torch.from_numpy(inputs)-fitted["mean"])/fitted["scale"]).clamp(-12, 12)
    return pair, odds, model(x).numpy()


def rerank(base, pair, odds, adjustment, strength, maximum_gap):
    rows = np.arange(len(base))
    p0, p1 = base[rows, pair[:, 0]], base[rows, pair[:, 1]]
    apply = p0 - p1 <= maximum_gap
    s = odds[apply] + strength * adjustment[apply]
    mass = p0[apply] + p1[apply]
    first = mass / (1 + np.exp(-s.clip(-35, 35)))
    result = base.copy()
    result[rows[apply], pair[apply, 0]] = first
    result[rows[apply], pair[apply, 1]] = mass - first
    return result

