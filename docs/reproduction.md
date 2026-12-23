# Reproducing the analyses

Commands start in the repository root unless a block changes directory. Use a fresh checkout and keep Python assertions enabled. The paper is a working paper. The directory name `ICML_reassessment` identifies the later analysis.

## 1. Checks with the supplied files

```bash
python scripts/check_results.py
python scripts/check_objectives.py
```

The first command uses only the standard library. It checks the nine core source digests in `configs/folds.json`, actor separation, denominators, the principal effect estimates and the fraction of the gap closed by the group mean. The second uses NumPy and PyTorch to test the real target and loss implementations with synthetic counts. It verifies that the two cross-entropy terms recover both the value and gradient of full cross-entropy.

[Build the PDF](../paper/source/README.md) with pdfLaTeX and BibTeX. All typeset figures are included. The [figure collection](../paper/figures.pdf) is available separately.

## 2. Data and splits

Obtain [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) from the authors. Fetch the actual Git LFS files under `VideoFlash` for media experiments. Place the dataset at `analysis/training/CREMA-D/`. Keep its original directory structure.

```bash
python scripts/prepare_crema.py analysis/training/CREMA-D/processedResults/tabulatedVotes.csv
```

For media work, append `--check-media` to check FLV headers for all 6,296 development clips. This detects LFS pointers. Full decoding occurs during feature extraction. The labels-only command reconstructs the historical manifest, including its original media status fields, from the joint audiovisual votes. It checks the original SHA-256 before writing three local files.

| Generated file | Purpose |
|---|---|
| `analysis/training/manifests/crema_d.json` | Primary model and media paths |
| `analysis/inputs/manifest_crema.json` | Compact clip, speaker, split and vote records |
| `analysis/inputs/cv_config.json` | Four outer folds and seed settings |

The original split uses seed 13 and 63/14/14 actors. Four exclusions leave 7,438 clips. Cross-validation pools the training and validation actors. The historical test actors remain separate. Group means and shuffled labels are computed inside each training fold. All out-of-fold scores use original votes.

## 3. Primary three-stream model

Use a separate environment for [training requirements](../analysis/training/requirements.txt). The historical run used PyTorch 2.8.0 with CUDA 12.8. The extraction scripts require an NVIDIA GPU and local model files. The fusion heads can run from cached features. Use Linux for archived extensions that use process locks.

The following directories are relative to `analysis/training/models/`. Follow the source terms for each checkpoint. The paper gives the encoder details in the appendix.

| Directory or file | Source | Revision or file |
|---|---|---|
| `face/face_yunet.onnx` | [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Verify the hash below |
| `face/beit_emotion_large/` | [BEiT-Large](https://huggingface.co/Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large) | `68cbe4de6a93` |
| `ser/hubert_superb_large/` | [HuBERT SUPERB ER](https://huggingface.co/superb/hubert-large-superb-er) | `ef1a2ebfd7cf` |
| `ser/odyssey_categorical/` | [Odyssey WavLM](https://huggingface.co/3loi/SER-Odyssey-Baseline-WavLM-Categorical-Attributes) | `50632bbc8b89` |
| `ser/wavlm_large_c1423ed/` | [WavLM-Large](https://huggingface.co/microsoft/wavlm-large) | `config.json` at `c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c` |

Each of the three emotion checkpoint folders needs a `provenance.json` file for the extractor report. For the two speech checkpoints, copy the respective `configs/crema_*_source.json` into the model directory under that name. For BEiT, record the actual repository name, revision and file hashes in a JSON object. Provide the model weights, configuration and processor files locally. Odyssey expects `pytorch_model.bin`.

```bash
cd analysis/training
python av_emotion_accuracy_20261209/prepare_native_faces.py
python av_emotion_accuracy_20261209/extract_beit_teacher.py train val
python av_emotion_accuracy_20261209/extract_hubert_superb.py train val
python av_emotion_accuracy_20261209/extract_odyssey.py train val
python crema_supervision_group_cv_20261213.py --out runs/primary
python crema_aligned_loss_cv_20261213.py --folds runs/primary/config.json --out runs/loss
```

The expected per-clip arrays contain eight windows with widths 3,079, 3,332 and 3,080. The respective cache directories are `crema_beit_emotion_large`, `crema_hubert_superb` and `crema_odyssey_categorical` under `analysis/training/cache/`. With those caches and the manifest available, start at the first cross-validation command. Use fresh output directories for new fits.

The comparison of training targets uses seeds 13, 37 and 71 for nine epochs. The aligned loss study compares ordinary cross-entropy, fixed weights and adaptive weights. The [optimizer ablations](../analysis/training/actor_context_20261210/strong_update.py) concern a separate historical predictor with additional feature caches, saved selections and reference predictions. Its aggregate results are in [optim.json](../results/optim.json). The auxiliary scripts keep these historical dependencies.

## 4. Lightweight replication

Use a separate Python 3.12 environment with [these dependencies](../ICML_reassessment/requirements.txt). Training used PyTorch 2.10.0 CPU and NumPy 1.26.4. The [analysis protocol](../ICML_reassessment/protocol.md) describes each condition. Place the two ONNX files under `analysis/training/实验结果/`. Check their SHA-256 digests.

```text
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_yunet.onnx
ae737990b2e8018d6343d9d6d58a49330aac8d02ff097a5d499ce6654eba757f  hse_embeddings.onnx
```

Use the original `finishedResponses.csv` and `finishedEmoResponses.csv` in the CREMA-D directory. Run the manifest command in section 2 first.

```bash
cd ICML_reassessment
python panels.py ../analysis/training/CREMA-D
python extract.py --project ../analysis/training --workers 6 --cache cache
python train.py --cache cache --mode AV AB BA V A SLS SM
python evaluate.py
python viewer_check.py
```

The panel split partitions 2,443 viewers into groups of 1,222 and 1,221 and accounts for 60,709 votes. The complete design yields 252 fitted heads in 28 fold files under `fits/`. Start with an empty directory when changing inputs. The trainer skips completed outputs. The evaluator writes local summaries beside its script. The archived summaries in [results](../results/) remain separate.

## 5. Additional analyses and evidence requirements

- **Alignment.** From the primary run, copy `oof_real.csv`, `oof_shuffle.csv`, `oof_matched_prior.csv` and `fold_audit.json` to `analysis/inputs/`, prefixing each filename with `cv_`. With the lightweight fits in place, run `python alignment.py` from `ICML_reassessment/`.
- **Human modality comparisons.** The historical `audit_modalities.py PROJECT` reads the CREMA-D table under `PROJECT/CREMA-D数据集/` and the RAVDESS S5 workbook under `PROJECT/RAVDESS数据集/`. It also checks the archived speech, pilot and song manifests. Once all derived outputs are available, `python verify.py --cache cache` checks the fitted heads and diagnostics.
- **Archived summaries.** The scripts `analysis/collect.py`, `reproduce.py` and `checks.py` use the original run archives or their extracted files. For this path use [the analysis environment](../analysis/requirements.txt). The material in Git contains aggregate results only.
- **Figure regeneration.** `python scripts/render_figures.py` uses the included summaries plus the primary out-of-fold predictions, fold audit and six transfer prediction tables under `analysis/inputs/`. The transfer filenames follow `{speech,song,msp}_{source,random}_frozen_io.csv`. The script regenerates TikZ plots from those files. The paper compiles without running it.
- **Planned extension.** `ICML_reassessment/confirm_primary.py` defines the matched-mean follow-up on primary features. The 252 completed lightweight fits do not include this proposed experiment.

## Data sources and terms

[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) is distributed under ODbL and DbCL terms. [RAVDESS media](https://doi.org/10.5281/zenodo.1188976) have CC BY-NC-SA 4.0 terms. The [RAVDESS S5 ratings](https://doi.org/10.1371/journal.pone.0196391.s008) accompany the dataset paper. [MSP-Face](https://github.com/3loi/MSP_Face) supplies the naturalistic transfer task. Follow the applicable releases and original video permissions. The repository omits the raw media, viewer records, per-clip files, model weights and private archives.
