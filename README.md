# Learning from Minority Votes in Audiovisual Emotion Recognition

**Working paper** · [Read the paper](paper/working-paper.pdf) · [Figures](paper/figures.pdf) · [Reproduction guide](docs/reproduction.md)

**Feihan Chen and Minqi Weng**  
School of Agricultural Economics and Rural Development, Renmin University of China  
Both authors contributed equally. Feihan Chen is the corresponding author.

## What can a model learn from the votes that did not win?

Two performances can receive six votes for *neutral* out of ten. For one performance, three other viewers may choose *fear*. For the other, three may choose *sadness*. Can a model learn that distinction from facial expressions and speech, then apply it to actors it has never seen?

We compare two ways of assigning training votes to CREMA-D clips. **Paired** keeps each clip's original votes. **Shuffled** exchanges whole vote distributions among clips with the same leading categories and sorted vote counts. This preserves the amount of disagreement and the group's category totals while changing which alternatives belong to which clip.

## Results on held-out actors

Four actor-disjoint folds cover 6,296 development clips from 77 actors. The 14 historical test actors stay outside these folds. Each metric uses the clips for which its target is defined.

| Metric | Eligible clips | Shuffled | Paired | Change |
|---|---:|---:|---:|---:|
| Conditional cross-entropy over alternatives, nats ↓ | 5,006 | 1.2118 | **1.1788** | −0.0330 |
| Exact top-two set accuracy ↑ | 3,894 | 56.88% | **58.94%** | +2.05 pp |
| Top-one accuracy ↑ | 5,956 | 81.51% | **82.03%** | +0.52 pp |
| Full cross-entropy, nats ↓ | 6,296 | 0.9710 | **0.9524** | −0.0186 |

Changes use unrounded scores. Conditional cross-entropy fell for 63 of 77 actors. The 95% actor-bootstrap interval for the paired difference was [−0.0398, −0.0257] nats, conditional on the fitted predictions.

**Why the control matters.** In a lightweight model, replacing each target with its training group's mean distribution closed 54% of the gap between shuffled and paired training. The paired-minus-mean interval included zero [−0.0155, 0.0024] nats. The primary three-stream model has yet to undergo this additional mean-control experiment.

## Check the reported numbers locally

From the repository root, use Python 3.11 or later.

```bash
python scripts/check_results.py
```

This standard-library check reads the included summaries, validates the actor folds and verifies nine primary source files against the recorded SHA-256 digests. With NumPy and PyTorch installed, run `python scripts/check_objectives.py` to test the target construction, loss decomposition and gradients on synthetic counts.

## Repository guide

| Path | Contents |
|---|---|
| [paper](paper/) | Working paper, figure collection and [LaTeX source](paper/source/) |
| [analysis/training](analysis/training/) | Frozen encoders, fusion, supervision controls, loss comparisons, optimizer and transfer experiments |
| [analysis](analysis/) | Scoring and audits for archived clip-level predictions |
| [ICML_reassessment](ICML_reassessment/) | Lightweight replication, group-mean control, viewer splits and modality studies |
| [configs](configs/) | Fixed actor folds, training settings and speech model provenance |
| [results](results/) | Aggregate estimates, intervals and experiment summaries |
| [scripts](scripts/) | Manifest preparation, numerical checks and figure generation |

The [reproduction guide](docs/reproduction.md) lists the inputs for each analysis. Raw recordings, individual ratings, per-clip prediction archives, feature caches and model weights are distributed separately by their respective owners or retained locally. The paper can be typeset directly from the included files.

## Citation

```bibtex
@unpublished{chenweng2026minority,
  title  = {Learning from Minority Votes in Audiovisual Emotion Recognition},
  author = {Chen, Feihan and Weng, Minqi},
  year   = {2026},
  note   = {Working paper, Renmin University of China},
  url    = {https://github.com/Taylor-Chan-ICS/minority-votes-av-emotion}
}
```

The authors retain rights to the manuscript and original code. The accompanying style files, pretrained models and datasets have their own terms.
