# AK paper stage v1

Additive extension for the completed `/home/salim/Ak` benchmark. Extract the ZIP
inside that project. Everything is placed below `runs/paper_stage_v1/`, which the
original training source fingerprint excludes. No existing project source file,
checkpoint, dataset or baseline result is replaced. Do not move these `.py` files
to the project root: that would change the original source fingerprint.

## Run all steps

Save `Ak_paper_stage_v1.zip` in `/home/salim/`, then paste this whole block:

```bash
(
  set -euo pipefail
  cd /home/salim/Ak
  source .venv/bin/activate
  unzip -n /home/salim/Ak_paper_stage_v1.zip -d /home/salim/Ak
  python -m pip install -c requirements.txt -r runs/paper_stage_v1/requirements-extra.txt
  python -m pip check
  python runs/paper_stage_v1/code/test_stage.py -v
  python -u runs/paper_stage_v1/code/run_next.py 2>&1 | tee -a runs/paper_stage_v1/paper_stage.log
)
```

No new dataset download or environment rebuild is required. Run while the GPU is
otherwise idle so timing is interpretable. These commands have not been executed
on your remote GPU by the author of this package. CUDA timings/results are produced
only when you run them locally. CPU validation details are in `VALIDATION.md`.

The runner always performs a read-only preflight: verify original image/mask bytes,
all 150 completed baseline configurations, original source hash and core package
versions, and test-image coverage/labels. It fails on inconsistent/missing baseline
artifacts rather than starting replacement baseline training. Package constraints
protect the pinned environment while adding fvcore.

## Four stages and outputs

| Stage | Work | Main outputs below `results/` |
|---|---|---|
| Audit | Rank SegFormer hard cases by mean error across seeds; reconstruct each case with its correct held-out checkpoint for all three seeds | `audit/panels/`, `selected_cases.csv`, `recomputed_cases.csv`, editable `reviewer_notes.csv` |
| Transfer | All five models × five source folds × three seeds × two directions: 150 evaluations, no training | `transfer/transfer_summary.csv`, `per_source_run.csv`, `all_predictions.csv`, paired and disease tables |
| Efficiency | Five predetermined checkpoint architectures; count at 640 and 512; time FP32/BF16 at batch 1 and 4 | `efficiency/complexity.csv`, `gpu_timing.csv`, `pipeline_timing.csv`, per-model JSON with raw samples/operator reports |
| Ablation | U-Net CE+Dice+severity, both datasets, five folds, three seeds: 30 new fits; reuse 30 baseline controls | `ablation/runs/`, `ablation_summary.csv`, `per_seed.csv`, `paired_comparisons.csv` |

Finally `paper/` receives CSV and LaTeX tables, an accuracy–latency figure, descriptive
Pareto flags, literature notes and interpretation guidance. Check `paper/RESULTS_README.md`.
Training validates every epoch; only validation selects checkpoints. Explicit test
evaluation follows each new ablation fit. Severity weight is fixed at the original
value 1.0. No search or target tuning is performed.

All external evaluations use the whole target dataset; the source fold is not a
target fold. Repeated predictions of a target image are not independent images.
Cross-transfer changes crop and disease as well as dataset. The hard-case panels
are intentionally selected failures, not a representative qualitative sample.

## Resume or run a subset

Rerun the same `run_next.py` command after interruption. Existing complete transfer
evaluations and efficiency profiles are checked and reused; partial ablation runs
use the original trainer's `--resume`. New parameters/code require a new `--out`
directory. Editable reviewer notes are preserved. Only one runner may use an output
directory at a time. The original trainer's deterministic warning policy is retained;
bitwise equality across CUDA builds/hardware is not promised.

```bash
# Preflight only:
python runs/paper_stage_v1/code/run_next.py --steps preflight

# Run the evaluation-only work first:
python runs/paper_stage_v1/code/run_next.py --steps audit transfer efficiency report

# Then add the 30 new fits and refresh the paper tables:
python runs/paper_stage_v1/code/run_next.py --steps ablation report
```

Use the same default options across subsets. `--out runs/paper_stage_v1/results_v2`
creates a separate protocol if parameters change. `--baseline` and `--manifest`
can point to alternate audited paths, but they must still describe the complete
fixed 2×5×5×3 baseline matrix. Do not change dataset preparation or the baseline tag.

## Important documentation correction

The retained rice cohort has 190 images at 300×300 and 216 at 640×640, not uniformly
300×300 as the original DATASET_VALIDATION.md stated. PDS has 240 images at 640×640.
Keep the original source untouched; cite this correction when writing the paper.
Both models' input normalization and native-resolution evaluation remain unchanged.

## Scope of validation

See `VALIDATION.md`. New CUDA timing and your trained checkpoints cannot be verified
without running on your server. The extension reports measured results, not guessed
5090 latencies. FLOP estimates retain unsupported operator reports. Compare paper
metrics only after matching their definition; read `METRIC_PROTOCOL.md` and
`LITERATURE_COMPARISON.md` before making cross-paper efficiency claims.
