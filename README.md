# Same Leaf, Different Masks: Auditing Leaf Disease Severity Benchmarks

Code and results for the paper *"Same Leaf, Different Masks: Auditing Leaf Disease Severity
Benchmarks"* by Akhtar Kamal, Salim Baloch, Mwanaharusi Mohd Juma and Selmane Amraoui
(Southwest University of Science and Technology, China, and Constructor University, Germany).
The manuscript is in preparation; citation details will be added after publication.

The study re-evaluates four segmentation networks (U-Net-R34, DeepLabV3+-R34, LinkNet-R18,
SegFormer-B2) and a direct severity regressor (ResNet-34) on two public three-class datasets,
PDS (240 images) and rice (406 images after excluding 44 records with contradictory masks), with
grouped five-fold cross-validation and three seeds. On top of the 150-run benchmark it adds an
annotation audit, a repeatability analysis on 22 rice images that the source data annotate
twice, an error decomposition, cross-dataset transfer, a severity-consistency loss experiment
and timing measurements.

All experiments are finished. This repository contains the code and every result table and
per-image prediction behind the paper, so each reported number can be checked without retraining.

## Contents

| Path | Contents |
|---|---|
| `Ak/` | Main project: data preparation, training, evaluation, transfer evaluation. Its own `README.md` explains every script |
| `Ak/splits/v1/` | The manifest and split files used by every run |
| `Ak/runs/benchmarks/baseline_v1/` | The 150 baseline runs: configs, training histories, partitions, per-image test predictions |
| `Ak/runs/paper_stage_v1/` | Hard-case audit, transfer, severity-consistency loss runs, timing and complexity, with `paper_stage.log` |
| `Ak/runs/paper_stage_v1/code/` | The scripts that produced `Ak/runs/paper_stage_v1/`, kept where they ran |
| `Ak/runs/paper_extra_v1/` | Agreement tables (`analysis_v3/`), repeatability (`noise_floor/`), dataset checks (`dataset_checks/`), result figures (`figures/`) |
| `Ak_extra/` | The five scripts that produced `Ak/runs/paper_extra_v1/` |
| `env/pip_freeze.txt` | Packages installed in `Ak/.venv` on the GPU server |
| `CHECKPOINTS.csv` | Every model checkpoint that belongs to these runs, with its size |
| `BUILD_REPORT.md` | Integrity checks made when the results were packaged on the GPU server |

## Not included

- **Datasets.** `Ak/download_data.py` fetches the pinned versions and checks their hashes:
  PDS, Kaggle [`alexzcheny/testdataset`](https://www.kaggle.com/datasets/alexzcheny/testdataset)
  version 7 (CC BY-NC 4.0), and rice, Kaggle
  [`slygirl/rice-leaf-disease-with-segmentation-labels`](https://www.kaggle.com/datasets/slygirl/rice-leaf-disease-with-segmentation-labels)
  version 1 (licence not stated). The rice images must not be redistributed.
- **Figures and panels that show dataset images** (`fig_qual_*.pdf` and the audit panels). They
  are reproduced by `Ak_extra/make_qualitative.py` once the datasets and checkpoints are present.
- **Model checkpoints** (`best.pt`, `last.pt`, about 95 GB). `CHECKPOINTS.csv` lists them; they
  are available from the authors on request. Copy them into the same relative paths under
  `Ak/runs/` to rerun transfer, repeatability or qualitative figures without retraining.

## Getting started

```bash
cd Ak
bash scripts/setup.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python download_data.py --datasets pds rice
python prepare_data.py
sha256sum data/processed/v1/manifest.csv splits/v1/manifest.csv
```

Both hashes must be `837835325d80a53310a1083ddac751782120563d71c0edade1a155676a85c976`.
`evaluate.py` refuses checkpoints trained on any other manifest. The scripts in `Ak_extra/`
default to the original server path; pass `--ak-root` if `Ak/` lives elsewhere.

## Rules that keep the results valid

- **Never add or edit `.py` files in `Ak/`.** Every run stores the SHA-256 over those files
  (`176cc2c87160fd9d203c7e9c405e99797488e764445d801926471c63002a8083`), and resuming or
  re-evaluating a run checks it. New code goes in a sibling folder, as `Ak_extra/` does.
- **Write new results to new folders.** The scripts refuse to overwrite earlier outputs.
- **Keep the manifest fixed.** A different split is a different protocol and needs new runs.

## How the results were produced

| Step | Command | Output |
|---|---|---|
| Data | `Ak/download_data.py`, `Ak/prepare_data.py` | `Ak/data/processed/v1/` (copy in `Ak/splits/v1/`) |
| Baseline, 150 runs | `python benchmark.py --tag baseline_v1 --evaluate-test` (in `Ak/`, section 5 of its README) | `Ak/runs/benchmarks/baseline_v1/` |
| Audit, transfer, ablation, timing | The scripts in `Ak/runs/paper_stage_v1/code/` | `Ak/runs/paper_stage_v1/results/` |
| Analyses and figures | The commands in `Ak_extra/README.md` | `Ak/runs/paper_extra_v1/` |

## Paper items and their sources

`extra/` is `Ak/runs/paper_extra_v1/`, `stage/` is `Ak/runs/paper_stage_v1/results/`.

| Paper item | Source |
|---|---|
| Fig. 1, severity distributions | `extra/figures/fig_severity_distribution.pdf` |
| Table I, image counts and severities | `extra/dataset_checks/collections.csv` |
| Sec. III: conflicting rice pairs | `extra/noise_floor/NOISE_FLOOR.md`, `Ak/splits/v1/annotation_conflicts.csv` |
| Sec. III: grade folders, `SegmentationClass2`, groups | `extra/dataset_checks/DATASET_CHECKS.md` |
| Table II, parameters and GMACs | `stage/paper/complexity_by_resolution.csv` (640 px rows) |
| Table III and per-disease accuracy (V-A) | `extra/analysis_v3/agreement.csv` |
| Fig. 2 and Fig. 11 (qualitative, not in repository) | images listed in `extra/figures/selection.csv` |
| Fig. 3 | `extra/figures/fig_bland_altman.pdf` |
| V-B, paired comparisons | `extra/analysis_v3/paired_baseline.csv` |
| Table IV | Ours: `extra/analysis_v3/zhao2025_format.csv`, `li2022_format.csv`; reported values transcribed from Zhao et al. (2025) and Li et al. (2022) |
| Table V and V-D | `extra/noise_floor/summary.csv`, `per_pair_summary.csv`, `NOISE_FLOOR.md` |
| V-D, range of SegFormer-B2 scores under mask choice | `extra/noise_floor/mask_choice.csv` |
| Fig. 4 | `extra/figures/fig_repeatability.pdf` (Fig. 5 is qualitative, not in repository) |
| V-E and Fig. 6 | `extra/analysis_v3/decomposition.csv`, `extra/figures/fig_iou_vs_error.pdf` |
| V-F and Fig. 7 | `extra/analysis_v3/rice_by_source.csv`, `extra/figures/fig_bb_by_collection.pdf` |
| Table VI and V-G | `extra/analysis_v3/transfer_by_source.csv`; all-rice column `stage/paper/transfer.csv`; constant row `extra/dataset_checks/transfer_constants.csv` |
| Fig. 8 (full-cohort penalized MAE) | `extra/figures/fig_transfer_penalized.pdf` |
| Fig. 9 (qualitative, not in repository) | images listed in `extra/figures/selection.csv` |
| V-H, severity-consistency loss | `stage/paper/ablation.csv`, `stage/ablation/paired_comparisons.csv` |
| V-I and Fig. 10, accuracy against latency | `stage/paper/gpu_timing.csv`, `stage/paper/pipeline_timing.csv`, `extra/figures/fig_accuracy_latency.pdf` |
| Fig. 12, Appendix C (conditional MAE) | `extra/figures/fig_transfer.pdf` |
| Appendix B, alternative cohort (428 images, 129 blast) | `extra/dataset_checks/collections.csv`, `extra/noise_floor/pairs.csv` |

## Decisions made during the project

- **Excluded records.** The 44 rice records forming 22 identical-image pairs with different
  masks are excluded from training and testing and used only for the repeatability analysis.
- **Near-duplicate check in the repeatability analysis.** The final run used
  `--phash-threshold 0`. Near matches at 4 to 8 bits were inspected and showed different leaves
  on the same white sheet, so no prediction was excluded.
- **Rice source collections** (D1 field 300 px, D2 `DSC_` images, D3 other white-background
  images) are inferred from image size and file name; the release does not record them.
- **Severity-consistency loss.** Only the `ce_dice_severity` variant of U-Net-R34 was trained
  (30 runs); it is compared with the `ce_dice` runs of `baseline_v1`.

## Known limitations

- LinkNet-R18 at FP32 and batch size 4 measured 46.5 ms against 8.3 ms at batch size 1, unlike
  every other model; unexplained, so the paper reports BF16 batch-1 timing only.
- fvcore 0.1.5 (used for the GMAC counts) is not in `Ak/requirements.txt`; see
  `env/pip_freeze.txt` before rerunning the efficiency stage.
- The paper-stage scripts were written for the original GPU server and may contain absolute
  paths; read them before running them elsewhere.
- The repeatability estimate rests on 22 images, 21 of them rice blast from one collection.

## Identifiers

| Item | SHA-256 |
|---|---|
| Code in `Ak/` (all `.py` files) | `176cc2c87160fd9d203c7e9c405e99797488e764445d801926471c63002a8083` |
| Manifest `Ak/splits/v1/manifest.csv` | `837835325d80a53310a1083ddac751782120563d71c0edade1a155676a85c976` |
| Paper-stage code (`extension_sha256` in `stage/*_complete.json`) | `8912000637d99db407f2da1cb8548390feeacc62ad224e87e57be6ceaa93ec76` |

## License

The code and results in this repository are released under the MIT License (see `LICENSE`).
The PDS and rice datasets are not included and remain under their original terms; see the dataset section above.
