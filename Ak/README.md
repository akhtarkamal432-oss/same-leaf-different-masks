# AK: plant disease severity estimation

A local Python project for `/home/salim/Ak`, designed for one RTX 5090 (32 GB).
It replaces notebook state with immutable dataset manifests, explicit checkpoints,
separate validation/test evaluation, and per-image results. It contains no notebook
credentials and does not use Colab, YOLO boxes, or classification labels as lesion masks.

## Status (20 November 2026)

The full benchmark and the follow-up experiments for the paper are finished. This folder is
the exact code that produced them: the SHA-256 over all `.py` files, computed as in
`akseverity/common.py:provenance()`, is
`176cc2c87160fd9d203c7e9c405e99797488e764445d801926471c63002a8083`, the same value stored in
every run's `config.json` and in `runs/paper_stage_v1/results/preflight.json`. The `.md` files
were revised on 20 November 2026; no `.py` file changed.

| Results folder | Produced by |
|---|---|
| `runs/benchmarks/baseline_v1/` | Section 5 below: 150 runs, per-image test predictions |
| `runs/paper_stage_v1/` | The scripts in `runs/paper_stage_v1/code/`: hard-case audit, cross-dataset transfer, severity-loss ablation, timing and complexity |
| `runs/paper_extra_v1/` | The scripts in `../Ak_extra/`: agreement statistics, repeatability, figures |

`../README.md` maps every table and figure of the paper to its source file and command.

Do not add or edit `.py` files in this folder (the hash skips only `.venv/`, `data/`, `runs/`
and `cache/`). Each run's identity includes that hash, so a new or changed file makes every
finished run fail its resume and identity checks. Keep new scripts in a sibling folder, as
`../Ak_extra/` does.

## 1. Install on your GPU machine

This folder is `Ak/` inside the project archive. The scripts derive their root from their
own location, so the parent folder does not matter. The paths below assume `/home/salim/Ak`.

```bash
cd /home/salim/Ak
nvidia-smi
bash scripts/setup.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
```

If a target `Ak/` directory already contains work, extract elsewhere first and copy the
new code after inspection; never delete old runs or datasets merely to install this project.

Setup chooses Python 3.11, 3.12 or 3.10 if available, creates `Ak/.venv`, installs
torch 2.9.1 + torchvision 0.24.1 with CUDA 12.8, installs pinned direct dependencies,
checks dependencies, and runs an actual BF16 CUDA convolution forward/backward.
It writes `environment.json` and the full installed `environment.lock.txt`.
An existing compatible NVIDIA driver is required; a separate system CUDA toolkit is
not needed for these wheels. The CUDA version shown by `nvidia-smi` can be newer
than the wheel's CUDA runtime.

If needed, choose the interpreter explicitly:

```bash
AK_PYTHON=python3.11 bash scripts/setup.sh
```

Python 3.13 is deliberately outside this pinned scientific stack. If the system only
has 3.13, obtain Python 3.11/3.12 before running setup. On Debian/Ubuntu, the matching
Python `venv` package must also be installed. Do not reuse `salenv` or another research
environment. Re-run `doctor.py` after any torch/driver change.

By default all project data, model downloads, outputs and the virtual environment
stay under this project's directory. Run all commands below from `/home/salim/Ak`.
The scripts derive their root from their location rather than hard-coding a foreign
machine path.

## 2. Download the datasets directly

```bash
python download_data.py --datasets pds rice
```

| Dataset | Direct archive | Role |
|---|---|---|
| PDS, version 7, about 848 MB | [Download](https://www.kaggle.com/api/v1/datasets/download/alexzcheny/testdataset?datasetVersionNumber=7) | Three-class field severity benchmark, 240 pairs |
| Rice, version 1, about 59 MB | [Download](https://www.kaggle.com/api/v1/datasets/download/slygirl/rice-leaf-disease-with-segmentation-labels?datasetVersionNumber=1) | Second three-class severity benchmark, 450 original pairs |
| PlantSeg, Zenodo v7, about 1.1 GB | [Download](https://zenodo.org/records/17719108/files/plantseg.zip?download=1) | Optional lesion-only resource; not a leaf-area severity dataset |

The public Kaggle downloads were accessible without authentication when validated.
The script checks archive hashes, extracts into a staging directory and records the
source URL/hash. If a provider later requires sign-in, use its dataset page and save
the downloaded ZIP as `data/raw/pds.zip` or `data/raw/rice.zip`, then rerun the script.
Never put an API key in a `.py` file. See `DATASET_VALIDATION.md` for verified hashes.

Optional download only:

```bash
python download_data.py --datasets plantseg
```

PlantSeg is deliberately **not** imported into the severity pipeline. Its paper states
that leaf boundaries are unannotated. See `LITERATURE_AND_BENCHMARK.md` for the reason.

## 3. Prepare and inspect once

```bash
python prepare_data.py
python preview_data.py
```

The paper used the manifest with SHA-256
`837835325d80a53310a1083ddac751782120563d71c0edade1a155676a85c976`. A copy of it and of the
other split files is in `splits/v1/`. After preparing the data, confirm the match:

```bash
sha256sum data/processed/v1/manifest.csv splits/v1/manifest.csv
```

Both lines must show that value. `evaluate.py` refuses checkpoints trained on a different
manifest, so a mismatch means the downloaded data differ; investigate before going on.

Inspect `data/processed/v1/annotation_preview.png`, `duplicate_candidates.csv`,
`annotation_conflicts.csv`, `fold_counts.csv` and `audit.json`. All models read `manifest.csv`. Original images
remain in `data/raw`; processed masks contain 0=background, 1=healthy, 2=lesion.
Padding during training uses ignored value 255. Rice masks are indexed PNGs; converting
them to grayscale would corrupt class IDs.

The importer excludes derived PDS images and repeated rice severity-folder copies.
It requires the expected counts and refuses unexpected mask values, missing pairs,
dimension mismatches or an existing prepared output directory. A failed preparation
may leave a partial directory; inspect it and choose a new `--out` to retry.

The real-data audit found **22 pairs of identical rice images with different masks**.
Default preparation preserves the raw records but excludes all 44 ambiguous records
from the primary benchmark, leaving **240 PDS + 406 rice = 646 records**. Review
`annotation_conflicts.csv` before making scientific conclusions. To reproduce the
full imported cohort as a separate sensitivity analysis, use a new output directory
and `--conflict-policy group`; contradictory records will remain in the same fold.
Do not mix its results with the default clean manifest.

To add verified source groups before freezing splits:

```bash
python prepare_data.py --out data/processed/v2 --groups-csv my_groups.csv
```

`my_groups.csv` contains `sample_id,group`; sample IDs come from the first manifest.
For v2, pass `--manifest data/processed/v2/manifest.csv` to every subsequent command.
Duplicate grouping is conservative but does not guarantee independent plants/sessions.

## 4. First development run

```bash
python train.py --model unet_r34 --dataset pds --fold 0 --seed 42
```

Default settings: size 640, microbatch 4, gradient accumulation 2, BF16, 100-epoch
ceiling, early-stopping patience 20, AdamW and CE+Dice. They are conservative starting
settings for 32 GB, not a promise of maximum GPU utilization. Do not increase image
size or change the microbatch partway through a comparison without recording a new
configuration. BatchNorm depends on the microbatch size.

The run is saved at `runs/pds/unet_r34/ce_dice/fold0_seed42/` with `best.pt`, `last.pt`,
`history.csv`, `config.json`, `partitions.csv`, `environment.json` and validation metrics.
Checkpoint selection uses validation severity MAE with an explicit penalty for
no-leaf predictions. Training does not touch the test set.

Inspect validation predictions during development:

```bash
python evaluate.py --checkpoint runs/pds/unet_r34/ce_dice/fold0_seed42/best.pt --split val --save-masks
python plot_results.py --predictions runs/pds/unet_r34/ce_dice/fold0_seed42/val/predictions.csv --masks runs/pds/unet_r34/ce_dice/fold0_seed42/val/masks --out runs/pds/unet_r34/ce_dice/fold0_seed42/val/figures
python baselines.py --dataset pds --fold 0 --split val --out runs/development_constants/pds_fold0
```

Resume an interrupted run with the **same arguments** plus `--resume`. Epoch-boundary
optimizer/scheduler/scaler and torch RNG states are restored. Config, manifest and
source-code hashes must match. Resuming a completed run is a checked no-op; code or
protocol changes require a new run directory/tag. Use `--run-dir` for alternative runs.
Training drops a final incomplete microbatch to avoid singleton BatchNorm batches;
shuffling changes which few images are omitted each epoch. Evaluation uses all images.

## 5. Run the benchmark

Start with a small validation-only comparison:

```bash
python benchmark.py --tag development_v1 --datasets pds rice --models unet_r34 linknet_r18 --folds 0 --seeds 42
```

Once the protocol is fixed, the complete benchmark is:

```bash
python benchmark.py --tag baseline_v1 --evaluate-test
python summarize.py --runs runs/benchmarks/baseline_v1 --out runs/reports/baseline_v1
```

This is **150 training runs**: two datasets × five models × five folds × three seeds.
These commands produced `runs/benchmarks/baseline_v1/` for the paper.
They run sequentially on one GPU; do not launch competing model processes. For an
unattended session use `tmux`/`screen` if available. Repeating the same command resumes
incomplete training and preserves completed results.

The five default models are U-Net-R34, DeepLabV3+-R34, LinkNet-R18, SegFormer-B2 and
a direct ResNet34 severity regressor. Optional model names: `unetpp_r34` and
`deeplabv3plus_r50`. All segmentation models use ImageNet-pretrained encoders;
SegFormer is explicitly initialized from `nvidia/mit-b2`, not ADE20K. The regressor
uses the same images and folds but no pixel loss.

Constant mean/median baselines are generated per fold when `--evaluate-test` is set.
The output summary includes pooled out-of-fold scores per seed and source-group
conditional bootstrap intervals. It keeps PDS and rice separate and rejects duplicate
seed/image records and validation predictions. No new accuracy numbers are assumed.

The package includes measured five-fold constant controls in `CONSTANT_BASELINES.md`
and `audits/`: global-median MAE is 13.074 pp on PDS and 14.467 pp on rice. These are
reference controls, not neural-model scores. The summary marks partial fold runs
with `complete_oof=False` and rejects results from different manifests.

## 6. Prespecified severity-loss ablation

```bash
python benchmark.py --tag severity_loss_v1 --models unet_r34 --losses ce_dice ce_dice_severity --evaluate-test
python summarize.py --runs runs/benchmarks/severity_loss_v1 --out runs/reports/severity_loss_v1
```

The extra term matches soft lesion/leaf area ratios. It is an experimental hypothesis;
do not claim it improves performance until the paired results support that conclusion.
This matrix adds 60 runs at the default datasets/folds/seeds. Pilot on validation first.

The paper did not use this command. Its ablation was run by the paper-stage scripts
(`runs/paper_stage_v1/code/`), which trained only the `ce_dice_severity` variant of U-Net-R34
(30 runs, weight 1.0 from `configs/default.yaml`) and compared it with the `ce_dice` runs
already in `baseline_v1`. Those 30 runs are in `runs/paper_stage_v1/results/ablation/runs/`.

## 7. Cross-dataset evaluation and prediction

Evaluate a PDS-only model on all rice images without target tuning:

```bash
python evaluate.py --checkpoint runs/pds/unet_r34/ce_dice/fold0_seed42/best.pt --external-dataset rice
```

Train a rice model with `--dataset rice` and reverse the direction using
`--external-dataset pds`. The evaluator rejects external groups overlapping source
training or validation. Keep these transfer results separate from in-dataset CV.

For the paper, the paper-stage scripts ran this command for all 75 baseline checkpoints in each
direction; `runs/paper_stage_v1/paper_stage.log` lists every call, and the pooled predictions
are in `runs/paper_stage_v1/results/transfer/all_predictions.csv`.

Evaluate the held-out PDS fold only after development is finished:

```bash
python evaluate.py --checkpoint runs/pds/unet_r34/ce_dice/fold0_seed42/best.pt --split test --save-masks
```

Predict a new leaf image:

```bash
python predict.py --checkpoint runs/pds/unet_r34/ce_dice/fold0_seed42/best.pt --image /path/to/leaf.jpg --out runs/predictions/leaf_001
```

Outputs are a canonical mask, colored overlay and JSON severity estimate. A model
that predicts no leaf returns an unavailable estimate, not a healthy/zero-severity
answer. The regressor produces JSON without a segmentation mask.

## 8. Measure speed fairly

```bash
python benchmark_speed.py --checkpoint runs/pds/unet_r34/ce_dice/fold0_seed42/best.pt --batch-size 4 --out runs/pds/unet_r34/ce_dice/fold0_seed42/speed.json
```

Timing uses CUDA events after warmup, batch-1 median/p95 latency, batch throughput,
peak allocated memory and parameter counts. It explicitly measures model forward time,
not disk-to-result application latency. Compare models on the same GPU/precision/size.

The cost figures in the paper did not come from this script. The efficiency stage of the
paper-stage scripts (`runs/paper_stage_v1/code/`) measured FP32 and BF16 at batch sizes 1 and 4 (30 warm-up calls, three
trials of 100 requests, a fresh process per model, TF32 and cuDNN autotuning off), counted
multiply-accumulate operations with fvcore 0.1.5, and timed the full image-to-severity
pipeline on 24 images. fvcore is not in `requirements.txt`; install it separately to rerun
that stage. Results: `runs/paper_stage_v1/results/paper/` (`gpu_timing.csv`,
`pipeline_timing.csv`, `complexity_by_resolution.csv`).

## Files

| File | Purpose |
|---|---|
| `scripts/setup.sh`, `doctor.py` | Isolated environment and real CUDA/BF16 check |
| `download_data.py` | Versioned/checksummed public downloads |
| `prepare_data.py`, `preview_data.py` | Canonical masks, duplicate audit, immutable group folds, annotation QA |
| `train.py` | One model/fold/seed with resumable checkpoints |
| `evaluate.py`, `predict.py` | Native-resolution metrics and new-image inference |
| `baselines.py`, `benchmark.py`, `summarize.py` | Constant controls, sequential experiment matrix, OOF summaries |
| `plot_results.py`, `benchmark_speed.py` | Failure diagnostics and GPU timing |
| `akseverity/` | Shared data, models, losses, metrics and utilities |
| `tests/test_correctness.py` | Padding, severity denominator, invalid outputs, groups, palette and loss checks |
| `LITERATURE_AND_BENCHMARK.md` | Literature, protocol, interpretation and research next steps |
| `CONSTANT_BASELINES.md`, `audits/` | Measured constant controls and annotation-conflict records |
| `DATASET_VALIDATION.md`, `VALIDATION.md` | What was actually checked before delivery |
| `splits/v1/` | Copy of the manifest and split files used for every run in the paper |
| `runs/` | Results of the paper (see Status above); checkpoints are listed in `../CHECKPOINTS.csv`, not included |
| `environment.json`, `environment.lock.txt` | Environment recorded by `scripts/setup.sh` and `doctor.py` on the GPU server at setup time; `../env/pip_freeze.txt` records the environment when the archive was built |

The GPU-specific setup and full research runs must execute on a GPU server. CPU smoke
tests are software checks, not evidence of research accuracy or RTX 5090 throughput.
