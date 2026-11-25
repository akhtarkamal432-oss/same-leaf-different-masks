# Paper-stage results

Baseline: 30 pooled model/dataset/seed metrics from 150 fits.

Completed additions: transfer, ablation, efficiency.

CSV tables retain full precision; LaTeX tables round to four decimals.

## Interpretation
- Baseline SD is across three seeds after pooling the five test folds within each seed.
- Transfer SD is across 15 source fits, evaluated on the same target images. It is not 15 independent target datasets.
- Ablation CIs are exploratory fixed-prediction paired group intervals. Training/selection uncertainty is not fully captured.
- Timing SD reflects repeated measurement windows, not seed variability. Read metric scopes before comparing FPS.
- Pareto membership is descriptive and uses point estimates; it is not a statistical superiority claim.
- The 512 table is a supplementary computation measurement. No 512-resolution accuracy is inferred from 640-resolution tests.
- Literature numbers are separately attributed in LITERATURE_COMPARISON.md and are not appended to the measured leaderboard.

## Paper framing
The completed baseline supports an empirical comparison. Standard model rankings alone do not establish a new method or state of the art. The paper should make a precise contribution through the annotation/duplicate audit, paired severity-versus-localization analysis, external transfer, and controlled loss/efficiency trade-offs. Report negative ablation or transfer results. Additional experiments chosen after inspecting test results are exploratory; use independent data for confirmation.

## Remaining human work
- Inspect audit/panels and fill audit/reviewer_notes.csv; investigate without silently altering the locked cohort.
- Check unsupported FLOP operators and the hardware snapshots before quoting cost measurements.
- Read the original papers and align task labels, splits, resolution, pretraining and counting conventions before making cross-paper claims.
- Decide whether the contribution is strong enough for the intended venue after transfer and ablation results are available.
