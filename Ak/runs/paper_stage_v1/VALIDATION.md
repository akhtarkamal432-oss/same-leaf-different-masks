# Validation completed before delivery

5 October 2026. Tests ran in a separate CPU environment using PyTorch 2.9.1+cpu,
torchvision 0.24.1+cpu, the original pinned project requirements, and
fvcore 0.1.5.post20221221. This is not an RTX 5090 benchmark run.

## Passed

- All 12 new correctness tests: MAC/FMA conventions, preserving non-MAC scalar
  counts, attention matrix products, visible unsupported operators, paired group
  intervals without seed/source-fit pseudoreplication, failed-prediction penalties,
  strict paired image coverage, output protocol guards, original source fingerprint
  exclusion, manifest/prediction agreement, deterministic pipeline sampling, and
  descriptive Pareto handling.
- All 8 existing project correctness tests.
- Forward tracing and operation counting for U-Net-R34, DeepLabV3+-R34,
  LinkNet-R18, SegFormer-B2 and ResNet34 regression at 64, 512 and 640 inputs.
  These smoke tests used random initialization and the factory's default
  architecture, not the user's unavailable trained checkpoints. The delivered
  profiler rebuilds each actual checkpoint's saved architecture.
- A real CPU U-Net CE+Dice+severity training epoch on synthetic RGB/mask data,
  best-checkpoint serialization/loading, held-out test evaluation and external
  rice-labeled synthetic dataset evaluation using the unchanged original scripts.
  These synthetic accuracy values are not research results and are not bundled.
- The preflight exercised all 150 configuration paths on a synthetic two-dataset,
  five-fold manifest. Removing one expected test prediction correctly blocked it.
- Paper aggregation recomputed all 10 neural model/dataset accuracy rows from the
  user's supplied predictions. Maximum MAE discrepancy from benchmark_summary.csv
  was 4.44e-16 pp; R² agreed exactly at reported precision.
- CSV/LaTeX export, cost-table joins and the comparison plot were exercised with
  synthetic timing fixtures. Plot layout was inspected; those artificial timings
  and plots are not deliverables and must never be quoted as GPU measurements.
- Python syntax compilation and CLI argument parsing passed.

## Not yet measured here

- Real GPU latency, throughput, memory, BF16 execution and raw hardware snapshots.
- External-transfer scores from the user's 150 saved checkpoints.
- The 30 full ablation fits and their held-out scores.
- Visual correctness of the user's hardest image annotations or predicted masks.

Those require the user’s `/home/salim/Ak` data/checkpoints and RTX 5090. The runner
performs those jobs and preserves their outputs. It reports OOM at a requested
throughput batch rather than silently shrinking the batch. Other execution errors
stop the pipeline for investigation. Rerunning the same command resumes completed
work through the recorded identities and original training resume mechanism.

No original source file was modified. No training weights, dataset images, fake
GPU results or synthetic validation datasets are included in this update.
