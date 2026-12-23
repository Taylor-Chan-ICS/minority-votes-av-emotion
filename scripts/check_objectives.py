"""Exercise the actual target builder and loss functions on synthetic vote counts."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ICML_reassessment"))
from train import build
from av_emotion.model import distribution_terms, loss_weights

counts = np.array([[6, 3, 1, 0, 0, 0], [6, 1, 0, 3, 0, 0], [6, 0, 3, 0, 1, 0],
                   [0, 0, 0, 1, 1, 8], [0, 1, 1, 0, 0, 8], [0, 0, 10, 0, 0, 0]])
(paired, mean, shuffled), audit = build(counts, ["paired", "mean", "perm101"])
torch.testing.assert_close(mean[:3], paired[:3].mean(0).expand(3, -1))
torch.testing.assert_close(shuffled.sort(1).values, paired.sort(1).values)
torch.testing.assert_close(shuffled.argmax(1), paired.argmax(1))
torch.testing.assert_close(shuffled.sum(0), paired.sum(0))
torch.manual_seed(13)
logits = torch.randn(paired.shape, requires_grad=True)
anchor = paired.argmax(1)
mass, tail = distribution_terms(logits, paired, anchor)
ce = -(paired * logits.log_softmax(1)).sum(1)
torch.testing.assert_close(mass + tail, ce)
torch.testing.assert_close(torch.autograd.grad((mass + tail).sum(), logits)[0],
                           torch.autograd.grad(ce.sum(), logits)[0])
weights = [loss_weights(counts, paired.numpy(), anchor.numpy(), name, 2., 2.)
           for name in ("fixed", "adaptive")]
disagreement = 1 - paired.max(1).values.numpy()
np.testing.assert_allclose(weights[0] @ disagreement, weights[1] @ disagreement, rtol=1e-6)
print("Passed target grouping, permutation, loss, gradient and total-weight checks.")
