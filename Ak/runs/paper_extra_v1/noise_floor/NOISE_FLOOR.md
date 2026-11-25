# Annotation noise floor (rice, repeat-annotated images)

22 pixel-identical image pairs with two different masks (rice_blast: 21, rice_bacterial_blight: 1).

Annotator vs annotator: mean |A-B| = 2.37 pp, median 1.17 pp, max 13.76 pp; mean lesion IoU between the two masks = 0.819, leaf IoU = 0.957.

Predictions dropped by the near-duplicate check (pHash distance <= 0 to a same-disease image the checkpoint trained or validated on): 0 of 3300.

| model | checkpoints | pairs | model-vs-annotation (pp) | annotation-vs-annotation (pp) | ratio | difference, 95% CI | lesion IoU model / annotators |
|---|---|---|---|---|---|---|---|
| unet_r34 | 15 | 22 | 2.63 ± 0.48 | 2.37 | 1.11 | 0.26 (-0.84 to 1.27) | 0.730 / 0.819 |
| segformer_b2 | 15 | 22 | 2.89 ± 0.48 | 2.37 | 1.22 | 0.52 (-0.52 to 1.56) | 0.746 / 0.819 |
| deeplabv3plus_r34 | 15 | 22 | 3.11 ± 1.29 | 2.37 | 1.31 | 0.74 (-0.32 to 1.67) | 0.712 / 0.819 |
| linknet_r18 | 15 | 22 | 3.12 ± 0.55 | 2.37 | 1.31 | 0.75 (-0.35 to 1.84) | 0.712 / 0.819 |
| regressor_r34 | 15 | 22 | 3.94 ± 0.91 | 2.37 | 1.66 | 1.57 (0.30 to 2.76) |  |

## Per pair

Median disagreement between the two annotations: 1.17 pp; 11 close pairs (at or below the median, their median 0.24 pp) and 11 disputed pairs (median 3.47 pp). Missing predictions: 0.

| model | pairs | above the equal-disagreement line | model disagreement, median on close pairs (pp) | on disputed pairs (pp) |
|---|---|---|---|---|
| deeplabv3plus_r34 | 22 | 16 | 2.27 | 3.84 |
| linknet_r18 | 22 | 16 | 2.01 | 3.13 |
| regressor_r34 | 22 | 17 | 3.61 | 4.18 |
| segformer_b2 | 22 | 15 | 1.64 | 2.84 |
| unet_r34 | 22 | 15 | 1.64 | 2.74 |

## Choice of reference mask (fixed checkpoints)

Held-out MAE on the 22 images if, for every image, the mask closer to (or farther from) the
checkpoint-averaged prediction were the reference. These are bounds for diagnosis, not
annotation policies.

| model | equal weighting (pp) | closer mask (pp) | farther mask (pp) | per-checkpoint choice (pp) | mask A only / mask B only (pp) |
|---|---|---|---|---|---|
| deeplabv3plus_r34 | 3.11 | 2.57 | 3.64 | 2.36 to 3.85 | 3.16 / 3.05 |
| linknet_r18 | 3.12 | 2.66 | 3.57 | 2.36 to 3.87 | 3.21 / 3.02 |
| regressor_r34 | 3.94 | 3.42 | 4.47 | 3.06 to 4.82 | 4.15 / 3.73 |
| segformer_b2 | 2.89 | 2.37 | 3.41 | 2.20 to 3.58 | 2.76 / 3.02 |
| unet_r34 | 2.63 | 1.98 | 3.27 | 1.79 to 3.46 | 2.84 / 2.41 |

Ratio near 1: the model disagrees with an annotation about as much as the two annotations
disagree with each other. The CI resamples pairs with errors averaged over checkpoints, so it
does not include retraining variability. Provenance of the two annotations is not documented
by the dataset; describe them as repeat annotations, not as two named annotators.
