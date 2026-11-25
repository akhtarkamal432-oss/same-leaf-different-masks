# Measured constant baselines

These are actual five-fold out-of-fold results computed on the audited primary
manifest: 240 PDS images and 406 rice images. They are simple statistical controls,
not neural-model results and not results copied from a paper.

For each held-out fold, every constant is fitted using only the three training
folds. The following fold is reserved for validation and does not contribute to
the constant. Each image receives exactly one held-out prediction per method.
The complete predictions are then pooled within each dataset.

| Training-only predictor | PDS MAE (percentage points) | Rice MAE (percentage points) |
|---|---:|---:|
| Global mean | 13.123 | 15.300 |
| Global median | 13.074 | 14.467 |
| Disease-specific mean | 7.803 | 10.222 |
| Disease-specific median | 7.991 | 9.937 |

Coverage is 100% for these controls, so penalized MAE equals ordinary MAE. The
disease-specific controls assume the correct disease label is already available;
this is extra information compared with an image-only deployment model. Report
that assumption when using them as comparators. Their relatively low errors show
why beating an overall mean alone is not enough to establish strong image-based
severity estimation.

Files:

- `audits/constant_baseline_scores.csv`: MAE, RMSE, bias, pooled R², coverage,
  disease-macro error and conditional source-group bootstrap intervals.
- `audits/constant_baseline_predictions.csv`: every held-out prediction, its sample
  ID, source group, disease and fold. There are 2,584 rows: 646 images × four controls.

These controls are deterministic for a given manifest, so their metadata uses
`seed=-1`; an across-training-seed SD is not applicable. Bootstrap intervals are
conditional on the selected dataset and fixed predictions. They do not validate
acquisition-session independence.

To reproduce them, `benchmark.py --evaluate-test` runs `baselines.py` for each
requested dataset/fold and `summarize.py` aggregates them together with model
results. To run only the controls, call `baselines.py --split test` for folds 0–4
on each dataset, giving each call a distinct `--out` directory, then summarize
their common parent directory.

Exact fold/group assignments depend on the pinned software, imported records,
split seed 42, five folds and pHash threshold 8. These numbers use the default
annotation-conflict exclusion policy. Changing any of those requires new results.
