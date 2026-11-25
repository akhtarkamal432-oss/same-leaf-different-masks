# Ak_extra: paper analyses and figures

Five scripts that read the finished runs and data in `Ak/`. None of them trains a model or
changes anything inside `Ak/`; they only write into the `--out` folder given to them.

Keep this folder next to `Ak/`, not inside it. Every run's identity includes a hash of the
`.py` files in `Ak/`, so a script placed there makes finished runs fail their identity checks.

All commands run in the foreground from this folder with Ak's environment. The scripts import
`paper_analysis.py` from this folder, so run them from here. If `Ak/` is not at
`/home/salim/Ak`, add `--ak-root <path to Ak>` to every command.

| Script | Device | Writes | Used in the paper for |
|---|---|---|---|
| `paper_analysis.py` | CPU | `runs/paper_extra_v1/analysis_v3/` | Agreement statistics, published-format tables, paired comparisons, rice collections, error decomposition, transfer diagnostics |
| `noise_floor.py` | GPU, then CPU | `runs/paper_extra_v1/noise_floor/` | Repeatability on the 22 rice images annotated twice, averaged and per image, and scores under each choice of reference mask (`mask_choice.csv`) |
| `dataset_checks.py` | CPU | `runs/paper_extra_v1/dataset_checks/` | Data section: images and severity per collection, grade folders, `SegmentationClass2`, transfer reference constants |
| `make_figures.py` | CPU | `runs/paper_extra_v1/figures/` | Severity distributions, Bland-Altman, repeatability, IoU against error, bacterial blight by source collection, transfer bars (full-cohort penalized and conditional MAE), accuracy against latency |
| `make_qualitative.py` | GPU | `runs/paper_extra_v1/figures/` | Typical, hardest, repeat-annotation and transfer examples, with `selection.csv` |

## Commands that produced the paper's results

```bash
cd /home/salim/Ak_extra

/home/salim/Ak/.venv/bin/python paper_analysis.py \
    --out /home/salim/Ak/runs/paper_extra_v1/analysis_v3 \
    --transfer /home/salim/Ak/runs/paper_stage_v1/results/transfer/all_predictions.csv \
    --include-constants

/home/salim/Ak/.venv/bin/python noise_floor.py predict --out /home/salim/Ak/runs/paper_extra_v1/noise_floor
/home/salim/Ak/.venv/bin/python noise_floor.py analyse --out /home/salim/Ak/runs/paper_extra_v1/noise_floor --phash-threshold 0

/home/salim/Ak/.venv/bin/python dataset_checks.py --out /home/salim/Ak/runs/paper_extra_v1/dataset_checks

/home/salim/Ak/.venv/bin/python make_figures.py --out /home/salim/Ak/runs/paper_extra_v1/figures
/home/salim/Ak/.venv/bin/python make_qualitative.py --out /home/salim/Ak/runs/paper_extra_v1/figures
```

Notes:

- `paper_analysis.py` refuses to write into a folder that is not empty, so a rerun needs a new
  `--out` (for example `analysis_v4`). The folders `analysis/` and `analysis_v2/` on the server
  are superseded by `analysis_v3/`.
- `noise_floor.py predict` skips checkpoints it has already scored; `analyse` overwrites its own
  tables. The near-duplicate check compares perceptual hashes with same-disease training images.
  Distances of 4 to 8 bits occurred between different leaves photographed on the same white
  sheet, so the paper used `--phash-threshold 0` (only identical hashes are excluded; none were).
- `predict` and `make_qualitative.py` need the checkpoints (`best.pt`) of the baseline runs.
- `make_figures.py` takes `--seg-model` (default `segformer_b2`) for the per-model figures.
