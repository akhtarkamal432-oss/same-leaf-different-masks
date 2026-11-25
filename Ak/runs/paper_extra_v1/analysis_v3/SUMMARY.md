# Extra paper analyses

Means ± SD over seeds (in-dataset) or over the 15 source fits (transfer). CIs are conditional
group bootstraps on fixed predictions; they do not include retraining variability.

## Agreement (pooled over diseases)

| dataset | model | MAE | CCC | bias | LoA |
|---|---|---|---|---|---|
| pds | deeplabv3plus_r34 | 1.263 ± 0.059 | 0.991 ± 0.001 | -0.092 ± 0.188 | -4.09 to 3.91 |
| pds | disease_mean | 7.803 | 0.648 | -0.050 | -21.81 to 21.71 |
| pds | disease_median | 7.991 | 0.616 | -0.857 | -23.54 to 21.82 |
| pds | global_mean | 13.123 | -0.005 | -0.009 | -30.02 to 30.00 |
| pds | global_median | 13.074 | -0.007 | -3.557 | -33.83 to 26.71 |
| pds | linknet_r18 | 1.623 ± 0.062 | 0.985 ± 0.001 | 0.268 ± 0.125 | -4.96 to 5.50 |
| pds | regressor_r34 | 3.269 ± 0.110 | 0.947 ± 0.002 | -0.353 ± 0.678 | -9.76 to 9.06 |
| pds | segformer_b2 | 1.238 ± 0.067 | 0.992 ± 0.001 | 0.086 ± 0.056 | -3.79 to 3.96 |
| pds | unet_r34 | 1.270 ± 0.041 | 0.991 ± 0.001 | -0.106 ± 0.107 | -4.23 to 4.02 |
| rice | deeplabv3plus_r34 | 2.879 ± 0.060 | 0.966 ± 0.003 | 0.103 ± 0.233 | -9.60 to 9.81 |
| rice | disease_mean | 10.222 | 0.595 | -0.008 | -28.15 to 28.13 |
| rice | disease_median | 9.937 | 0.587 | -2.373 | -30.54 to 25.79 |
| rice | global_mean | 15.300 | -0.002 | -0.007 | -37.02 to 37.01 |
| rice | global_median | 14.467 | -0.002 | -6.665 | -43.69 to 30.36 |
| rice | linknet_r18 | 2.871 ± 0.077 | 0.967 ± 0.000 | 0.076 ± 0.244 | -9.42 to 9.58 |
| rice | regressor_r34 | 4.539 ± 0.139 | 0.921 ± 0.006 | -0.385 ± 0.223 | -14.61 to 13.84 |
| rice | segformer_b2 | 2.513 ± 0.146 | 0.973 ± 0.004 | 0.065 ± 0.261 | -8.59 to 8.72 |
| rice | unet_r34 | 2.920 ± 0.040 | 0.960 ± 0.006 | -0.079 ± 0.137 | -10.49 to 10.33 |

## Agreement per disease

| dataset | disease | model | MAE | CCC | bias | LoA |
|---|---|---|---|---|---|---|
| pds | cedar_apple_rust | deeplabv3plus_r34 | 0.234 ± 0.027 | 0.958 ± 0.011 | -0.066 ± 0.037 | -0.68 to 0.55 |
| pds | soybean_bacterial_blight | deeplabv3plus_r34 | 1.600 ± 0.133 | 0.980 ± 0.004 | -0.021 ± 0.262 | -4.25 to 4.21 |
| pds | wheat_stripe_rust | deeplabv3plus_r34 | 1.954 ± 0.047 | 0.985 ± 0.001 | -0.188 ± 0.378 | -5.64 to 5.26 |
| pds | cedar_apple_rust | disease_mean | 0.878 | -0.001 | 0.000 | -2.14 to 2.14 |
| pds | soybean_bacterial_blight | disease_mean | 8.924 | -0.041 | -0.008 | -20.85 to 20.84 |
| pds | wheat_stripe_rust | disease_mean | 13.608 | -0.039 | -0.142 | -31.65 to 31.37 |
| pds | cedar_apple_rust | disease_median | 0.841 | 0.002 | -0.264 | -2.40 to 1.87 |
| pds | soybean_bacterial_blight | disease_median | 8.943 | -0.030 | -0.509 | -21.28 to 20.27 |
| pds | wheat_stripe_rust | disease_median | 14.189 | -0.089 | -1.799 | -35.18 to 31.59 |
| pds | cedar_apple_rust | global_mean | 15.079 | -0.000 | 15.079 | 12.61 to 17.55 |
| pds | soybean_bacterial_blight | global_mean | 11.015 | 0.005 | -9.256 | -29.49 to 10.98 |
| pds | wheat_stripe_rust | global_mean | 13.276 | -0.013 | -5.850 | -36.80 to 25.10 |
| pds | cedar_apple_rust | global_median | 11.574 | -0.000 | 11.574 | 7.20 to 15.95 |
| pds | soybean_bacterial_blight | global_median | 13.391 | 0.019 | -12.787 | -32.95 to 7.37 |
| pds | wheat_stripe_rust | global_median | 14.257 | -0.025 | -9.458 | -40.91 to 21.99 |
| pds | cedar_apple_rust | linknet_r18 | 0.392 ± 0.041 | 0.888 ± 0.021 | 0.157 ± 0.063 | -0.89 to 1.21 |
| pds | soybean_bacterial_blight | linknet_r18 | 1.845 ± 0.173 | 0.972 ± 0.004 | 0.491 ± 0.253 | -4.44 to 5.42 |
| pds | wheat_stripe_rust | linknet_r18 | 2.631 ± 0.206 | 0.971 ± 0.005 | 0.155 ± 0.065 | -7.37 to 7.68 |
| pds | cedar_apple_rust | regressor_r34 | 0.946 ± 0.039 | 0.384 ± 0.083 | -0.047 ± 0.203 | -2.60 to 2.51 |
| pds | soybean_bacterial_blight | regressor_r34 | 3.947 ± 0.199 | 0.862 ± 0.015 | -0.158 ± 0.937 | -10.27 to 9.95 |
| pds | wheat_stripe_rust | regressor_r34 | 4.913 ± 0.191 | 0.904 ± 0.002 | -0.854 ± 1.065 | -13.33 to 11.62 |
| pds | cedar_apple_rust | segformer_b2 | 0.226 ± 0.014 | 0.957 ± 0.006 | -0.059 ± 0.037 | -0.67 to 0.55 |
| pds | soybean_bacterial_blight | segformer_b2 | 1.542 ± 0.037 | 0.982 ± 0.001 | 0.113 ± 0.277 | -3.88 to 4.11 |
| pds | wheat_stripe_rust | segformer_b2 | 1.947 ± 0.154 | 0.985 ± 0.003 | 0.204 ± 0.270 | -5.14 to 5.55 |
| pds | cedar_apple_rust | unet_r34 | 0.240 ± 0.023 | 0.951 ± 0.021 | -0.017 ± 0.046 | -0.69 to 0.66 |
| pds | soybean_bacterial_blight | unet_r34 | 1.567 ± 0.124 | 0.978 ± 0.004 | 0.085 ± 0.106 | -4.32 to 4.49 |
| pds | wheat_stripe_rust | unet_r34 | 2.005 ± 0.020 | 0.984 ± 0.001 | -0.385 ± 0.321 | -5.93 to 5.16 |
| rice | rice_bacterial_blight | deeplabv3plus_r34 | 4.623 ± 0.187 | 0.948 ± 0.001 | 0.300 ± 0.327 | -12.65 to 13.25 |
| rice | rice_blast | deeplabv3plus_r34 | 3.134 ± 0.349 | 0.923 ± 0.020 | -0.189 ± 0.436 | -10.21 to 9.83 |
| rice | rice_brown_spot | deeplabv3plus_r34 | 0.975 ± 0.105 | 0.932 ± 0.018 | 0.118 ± 0.095 | -3.99 to 4.23 |
| rice | rice_bacterial_blight | disease_mean | 16.676 | -0.002 | -0.022 | -39.48 to 39.43 |
| rice | rice_blast | disease_mean | 10.728 | -0.029 | 0.032 | -26.28 to 26.34 |
| rice | rice_brown_spot | disease_mean | 3.489 | -0.021 | -0.023 | -10.96 to 10.92 |
| rice | rice_bacterial_blight | disease_median | 16.643 | -0.005 | -2.129 | -41.69 to 37.43 |
| rice | rice_blast | disease_median | 10.478 | -0.016 | -3.274 | -29.44 to 22.89 |
| rice | rice_brown_spot | disease_median | 2.932 | -0.005 | -1.966 | -12.79 to 8.86 |
| rice | rice_bacterial_blight | global_mean | 19.326 | -0.001 | -14.574 | -54.00 to 24.85 |
| rice | rice_blast | global_mean | 10.638 | -0.012 | 0.267 | -25.72 to 26.26 |
| rice | rice_brown_spot | global_mean | 14.685 | -0.001 | 14.169 | 3.29 to 25.04 |
| rice | rice_bacterial_blight | global_median | 22.959 | -0.001 | -21.237 | -60.69 to 18.21 |
| rice | rice_blast | global_median | 10.677 | -0.007 | -6.388 | -32.33 to 19.56 |
| rice | rice_brown_spot | global_median | 8.817 | -0.007 | 7.514 | -3.43 to 18.46 |
| rice | rice_bacterial_blight | linknet_r18 | 4.551 ± 0.174 | 0.948 ± 0.004 | -0.389 ± 0.503 | -13.25 to 12.47 |
| rice | rice_blast | linknet_r18 | 3.025 ± 0.310 | 0.935 ± 0.009 | 0.370 ± 0.476 | -8.83 to 9.57 |
| rice | rice_brown_spot | linknet_r18 | 1.103 ± 0.103 | 0.924 ± 0.019 | 0.323 ± 0.082 | -4.02 to 4.67 |
| rice | rice_bacterial_blight | regressor_r34 | 7.071 ± 0.294 | 0.859 ± 0.014 | -0.744 ± 0.437 | -20.73 to 19.25 |
| rice | rice_blast | regressor_r34 | 4.625 ± 0.307 | 0.867 ± 0.026 | -0.485 ± 0.623 | -12.85 to 11.88 |
| rice | rice_brown_spot | regressor_r34 | 1.980 ± 0.093 | 0.800 ± 0.017 | 0.041 ± 0.106 | -6.51 to 6.59 |
| rice | rice_bacterial_blight | segformer_b2 | 4.134 ± 0.330 | 0.953 ± 0.008 | -0.005 ± 0.358 | -12.17 to 12.16 |
| rice | rice_blast | segformer_b2 | 2.610 ± 0.141 | 0.952 ± 0.011 | 0.192 ± 0.315 | -7.75 to 8.13 |
| rice | rice_brown_spot | segformer_b2 | 0.844 ± 0.042 | 0.950 ± 0.006 | 0.044 ± 0.145 | -3.36 to 3.45 |
| rice | rice_bacterial_blight | unet_r34 | 4.511 ± 0.351 | 0.937 ± 0.018 | -0.601 ± 0.162 | -14.55 to 13.35 |
| rice | rice_blast | unet_r34 | 3.238 ± 0.163 | 0.916 ± 0.011 | 0.076 ± 0.193 | -10.35 to 10.50 |
| rice | rice_brown_spot | unet_r34 | 1.122 ± 0.121 | 0.922 ± 0.013 | 0.325 ± 0.090 | -4.22 to 4.87 |

## PDS in the format of Zhao et al. (2025), %

Class IoU averaged over the three diseases. Their split was a single random 60/40 per disease.

| model | iou_bg | iou_healthy | iou_lesion | miou_3class | mf1_3class |
|---|---|---|---|---|---|
| deeplabv3plus_r34 | 98.48 | 89.59 | 76.35 | 88.14 | 93.42 |
| linknet_r18 | 97.84 | 86.59 | 74.24 | 86.22 | 92.27 |
| segformer_b2 | 98.41 | 90.94 | 81.20 | 90.18 | 94.68 |
| unet_r34 | 98.58 | 91.24 | 80.77 | 90.20 | 94.67 |

| disease | model | R2 | RMSE |
|---|---|---|---|
| cedar_apple_rust | deeplabv3plus_r34 | 0.912 ± 0.024 | 0.32 ± 0.04 |
| soybean_bacterial_blight | deeplabv3plus_r34 | 0.956 ± 0.009 | 2.16 ± 0.23 |
| wheat_stripe_rust | deeplabv3plus_r34 | 0.968 ± 0.002 | 2.79 ± 0.09 |
| cedar_apple_rust | linknet_r18 | 0.734 ± 0.061 | 0.56 ± 0.07 |
| soybean_bacterial_blight | linknet_r18 | 0.938 ± 0.011 | 2.56 ± 0.22 |
| wheat_stripe_rust | linknet_r18 | 0.939 ± 0.010 | 3.82 ± 0.33 |
| cedar_apple_rust | segformer_b2 | 0.915 ± 0.012 | 0.32 ± 0.02 |
| soybean_bacterial_blight | segformer_b2 | 0.961 ± 0.002 | 2.04 ± 0.05 |
| wheat_stripe_rust | segformer_b2 | 0.969 ± 0.006 | 2.72 ± 0.28 |
| cedar_apple_rust | unet_r34 | 0.895 ± 0.046 | 0.35 ± 0.07 |
| soybean_bacterial_blight | unet_r34 | 0.953 ± 0.009 | 2.23 ± 0.21 |
| wheat_stripe_rust | unet_r34 | 0.966 ± 0.003 | 2.85 ± 0.13 |

## Rice in the format of Li et al. (2022), %

Lesion IoU is computed on each disease's images with one merged lesion class, so it cannot be
penalised for confusing disease types; Li et al. used disease-specific classes. Grade = exact
agreement on their area-based scale (their brown-spot rule also counts lesions; not applied here).

| model | iou_bg | iou_leaf_healthy | miou_5class | iou_lesion_rice_bacterial_blight | iou_lesion_rice_blast | iou_lesion_rice_brown_spot | grade_ALL | grade_rice_bacterial_blight | grade_rice_blast | grade_rice_brown_spot |
|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus_r34 | 98.54 | 89.59 | 77.53 | 71.34 | 66.76 | 61.43 | 84.8 | 75.9 | 80.6 | 96.7 |
| linknet_r18 | 98.38 | 88.83 | 77.32 | 72.08 | 66.17 | 61.16 | 84.8 | 74.8 | 81.8 | 96.9 |
| regressor_r34 |  |  |  |  |  |  | 77.6 | 62.2 | 74.7 | 94.9 |
| segformer_b2 | 98.77 | 90.94 | 80.34 | 74.74 | 71.04 | 66.22 | 86.9 | 77.9 | 85.5 | 96.9 |
| unet_r34 | 98.47 | 89.37 | 78.15 | 72.53 | 68.50 | 61.90 | 86.0 | 77.5 | 82.7 | 96.9 |

## Paired model comparisons (penalized MAE, a minus b, pp)

| dataset | model_a | model_b | diff | CI95 | ci_bonf_excludes_0 | per_seed_diffs | same_sign_all_seeds |
|---|---|---|---|---|---|---|---|
| pds | deeplabv3plus_r34 | linknet_r18 | -0.360 | -0.503 to -0.223 | True | -0.308;-0.390;-0.382 | True |
| pds | deeplabv3plus_r34 | regressor_r34 | -2.006 | -2.379 to -1.663 | True | -1.860;-2.062;-2.096 | True |
| pds | deeplabv3plus_r34 | segformer_b2 | 0.024 | -0.121 to 0.168 | False | 0.064;0.124;-0.115 | False |
| pds | deeplabv3plus_r34 | unet_r34 | -0.008 | -0.108 to 0.091 | False | -0.019;0.027;-0.031 | False |
| pds | linknet_r18 | regressor_r34 | -1.646 | -2.025 to -1.281 | True | -1.552;-1.673;-1.713 | True |
| pds | linknet_r18 | segformer_b2 | 0.384 | 0.218 to 0.556 | True | 0.372;0.514;0.267 | True |
| pds | linknet_r18 | unet_r34 | 0.352 | 0.217 to 0.493 | True | 0.289;0.416;0.351 | True |
| pds | regressor_r34 | segformer_b2 | 2.030 | 1.679 to 2.406 | True | 1.923;2.187;1.981 | True |
| pds | regressor_r34 | unet_r34 | 1.998 | 1.662 to 2.360 | True | 1.841;2.089;2.064 | True |
| pds | segformer_b2 | unet_r34 | -0.032 | -0.195 to 0.129 | False | -0.082;-0.098;0.084 | False |
| rice | deeplabv3plus_r34 | linknet_r18 | 0.007 | -0.224 to 0.213 | False | 0.006;0.039;-0.022 | False |
| rice | deeplabv3plus_r34 | regressor_r34 | -1.660 | -2.119 to -1.234 | True | -1.477;-1.867;-1.637 | True |
| rice | deeplabv3plus_r34 | segformer_b2 | 0.366 | 0.158 to 0.575 | True | 0.347;0.481;0.270 | True |
| rice | deeplabv3plus_r34 | unet_r34 | -0.041 | -0.226 to 0.139 | False | 0.052;-0.140;-0.035 | False |
| rice | linknet_r18 | regressor_r34 | -1.668 | -2.092 to -1.256 | True | -1.483;-1.906;-1.615 | True |
| rice | linknet_r18 | segformer_b2 | 0.358 | 0.077 to 0.642 | False | 0.341;0.442;0.292 | True |
| rice | linknet_r18 | unet_r34 | -0.049 | -0.270 to 0.175 | False | 0.046;-0.179;-0.013 | False |
| rice | regressor_r34 | segformer_b2 | 2.026 | 1.579 to 2.485 | True | 1.824;2.348;1.907 | True |
| rice | regressor_r34 | unet_r34 | 1.619 | 1.173 to 2.091 | True | 1.530;1.727;1.602 | True |
| rice | segformer_b2 | unet_r34 | -0.407 | -0.661 to -0.157 | True | -0.295;-0.621;-0.305 | True |

## Rice by inferred source collection

| model | source | n_images | diseases | MAE | CCC |
|---|---|---|---|---|---|
| deeplabv3plus_r34 | D1_field_300px | 190 | rice_bacterial_blight,rice_blast,rice_brown_spot | 2.433 ± 0.266 | 0.956 ± 0.013 |
| deeplabv3plus_r34 | D2_whitebg_DSC | 80 | rice_bacterial_blight,rice_brown_spot | 2.383 ± 0.120 | 0.934 ± 0.002 |
| deeplabv3plus_r34 | D3_whitebg_other | 136 | rice_bacterial_blight,rice_blast,rice_brown_spot | 3.793 ± 0.214 | 0.963 ± 0.004 |
| linknet_r18 | D1_field_300px | 190 | rice_bacterial_blight,rice_blast,rice_brown_spot | 2.539 ± 0.058 | 0.948 ± 0.006 |
| linknet_r18 | D2_whitebg_DSC | 80 | rice_bacterial_blight,rice_brown_spot | 2.399 ± 0.235 | 0.932 ± 0.009 |
| linknet_r18 | D3_whitebg_other | 136 | rice_bacterial_blight,rice_blast,rice_brown_spot | 3.613 ± 0.249 | 0.970 ± 0.004 |
| regressor_r34 | D1_field_300px | 190 | rice_bacterial_blight,rice_blast,rice_brown_spot | 4.498 ± 0.364 | 0.872 ± 0.020 |
| regressor_r34 | D2_whitebg_DSC | 80 | rice_bacterial_blight,rice_brown_spot | 3.542 ± 0.334 | 0.797 ± 0.032 |
| regressor_r34 | D3_whitebg_other | 136 | rice_bacterial_blight,rice_blast,rice_brown_spot | 5.184 ± 0.056 | 0.935 ± 0.001 |
| segformer_b2 | D1_field_300px | 190 | rice_bacterial_blight,rice_blast,rice_brown_spot | 2.053 ± 0.150 | 0.968 ± 0.005 |
| segformer_b2 | D2_whitebg_DSC | 80 | rice_bacterial_blight,rice_brown_spot | 1.959 ± 0.117 | 0.954 ± 0.006 |
| segformer_b2 | D3_whitebg_other | 136 | rice_bacterial_blight,rice_blast,rice_brown_spot | 3.482 ± 0.199 | 0.967 ± 0.005 |
| unet_r34 | D1_field_300px | 190 | rice_bacterial_blight,rice_blast,rice_brown_spot | 2.668 ± 0.294 | 0.943 ± 0.024 |
| unet_r34 | D2_whitebg_DSC | 80 | rice_bacterial_blight,rice_brown_spot | 2.370 ± 0.318 | 0.930 ± 0.019 |
| unet_r34 | D3_whitebg_other | 136 | rice_bacterial_blight,rice_blast,rice_brown_spot | 3.596 ± 0.106 | 0.961 ± 0.002 |

## Rice by source collection and disease

| disease | source | model | n_images | MAE | CCC |
|---|---|---|---|---|---|
| rice_bacterial_blight | D1_field_300px | deeplabv3plus_r34 | 46 | 5.922 ± 0.282 | 0.895 ± 0.019 |
| rice_blast | D1_field_300px | deeplabv3plus_r34 | 50 | 2.594 ± 0.814 | 0.930 ± 0.051 |
| rice_brown_spot | D1_field_300px | deeplabv3plus_r34 | 94 | 0.640 ± 0.100 | 0.890 ± 0.074 |
| rice_bacterial_blight | D2_whitebg_DSC | deeplabv3plus_r34 | 40 | 2.764 ± 0.295 | 0.931 ± 0.012 |
| rice_brown_spot | D2_whitebg_DSC | deeplabv3plus_r34 | 40 | 2.001 ± 0.185 | 0.925 ± 0.011 |
| rice_bacterial_blight | D3_whitebg_other | deeplabv3plus_r34 | 62 | 4.859 ± 0.614 | 0.920 ± 0.012 |
| rice_blast | D3_whitebg_other | deeplabv3plus_r34 | 58 | 3.599 ± 0.213 | 0.909 ± 0.011 |
| rice_brown_spot | D3_whitebg_other | deeplabv3plus_r34 | 16 | 0.371 ± 0.049 | 0.947 ± 0.024 |
| rice_bacterial_blight | D1_field_300px | linknet_r18 | 46 | 6.183 ± 0.638 | 0.869 ± 0.031 |
| rice_blast | D1_field_300px | linknet_r18 | 50 | 2.580 ± 0.427 | 0.932 ± 0.013 |
| rice_brown_spot | D1_field_300px | linknet_r18 | 94 | 0.735 ± 0.043 | 0.879 ± 0.029 |
| rice_bacterial_blight | D2_whitebg_DSC | linknet_r18 | 40 | 2.614 ± 0.329 | 0.932 ± 0.015 |
| rice_brown_spot | D2_whitebg_DSC | linknet_r18 | 40 | 2.183 ± 0.251 | 0.919 ± 0.020 |
| rice_bacterial_blight | D3_whitebg_other | linknet_r18 | 62 | 4.591 ± 0.480 | 0.937 ± 0.011 |
| rice_blast | D3_whitebg_other | linknet_r18 | 58 | 3.408 ± 0.246 | 0.929 ± 0.014 |
| rice_brown_spot | D3_whitebg_other | linknet_r18 | 16 | 0.569 ± 0.125 | 0.800 ± 0.088 |
| rice_bacterial_blight | D1_field_300px | regressor_r34 | 46 | 10.349 ± 1.007 | 0.599 ± 0.077 |
| rice_blast | D1_field_300px | regressor_r34 | 50 | 4.630 ± 0.378 | 0.835 ± 0.027 |
| rice_brown_spot | D1_field_300px | regressor_r34 | 94 | 1.565 ± 0.049 | 0.540 ± 0.024 |
| rice_bacterial_blight | D2_whitebg_DSC | regressor_r34 | 40 | 4.148 ± 0.531 | 0.757 ± 0.049 |
| rice_brown_spot | D2_whitebg_DSC | regressor_r34 | 40 | 2.936 ± 0.317 | 0.816 ± 0.027 |
| rice_bacterial_blight | D3_whitebg_other | regressor_r34 | 62 | 6.524 ± 0.464 | 0.838 ± 0.018 |
| rice_blast | D3_whitebg_other | regressor_r34 | 58 | 4.622 ± 0.409 | 0.871 ± 0.030 |
| rice_brown_spot | D3_whitebg_other | regressor_r34 | 16 | 2.031 ± 0.302 | 0.013 ± 0.043 |
| rice_bacterial_blight | D1_field_300px | segformer_b2 | 46 | 5.374 ± 0.486 | 0.908 ± 0.015 |
| rice_blast | D1_field_300px | segformer_b2 | 50 | 1.797 ± 0.104 | 0.977 ± 0.004 |
| rice_brown_spot | D1_field_300px | segformer_b2 | 94 | 0.563 ± 0.024 | 0.918 ± 0.011 |
| rice_bacterial_blight | D2_whitebg_DSC | segformer_b2 | 40 | 2.239 ± 0.212 | 0.950 ± 0.006 |
| rice_brown_spot | D2_whitebg_DSC | segformer_b2 | 40 | 1.679 ± 0.103 | 0.947 ± 0.007 |
| rice_bacterial_blight | D3_whitebg_other | segformer_b2 | 62 | 4.437 ± 0.433 | 0.928 ± 0.014 |
| rice_blast | D3_whitebg_other | segformer_b2 | 58 | 3.310 ± 0.173 | 0.925 ± 0.019 |
| rice_brown_spot | D3_whitebg_other | segformer_b2 | 16 | 0.406 ± 0.113 | 0.889 ± 0.061 |
| rice_bacterial_blight | D1_field_300px | unet_r34 | 46 | 6.465 ± 1.589 | 0.858 ± 0.082 |
| rice_blast | D1_field_300px | unet_r34 | 50 | 2.827 ± 0.280 | 0.918 ± 0.020 |
| rice_brown_spot | D1_field_300px | unet_r34 | 94 | 0.725 ± 0.043 | 0.884 ± 0.015 |
| rice_bacterial_blight | D2_whitebg_DSC | unet_r34 | 40 | 2.386 ± 0.305 | 0.936 ± 0.018 |
| rice_brown_spot | D2_whitebg_DSC | unet_r34 | 40 | 2.355 ± 0.354 | 0.912 ± 0.022 |
| rice_bacterial_blight | D3_whitebg_other | unet_r34 | 62 | 4.431 ± 0.177 | 0.918 ± 0.007 |
| rice_blast | D3_whitebg_other | unet_r34 | 58 | 3.593 ± 0.065 | 0.906 ± 0.005 |
| rice_brown_spot | D3_whitebg_other | unet_r34 | 16 | 0.370 ± 0.023 | 0.952 ± 0.025 |

## Where the in-dataset error comes from

| dataset | disease | model | mae | lesion_only_mae | leaf_only_median | lesion_pixel_ratio_median | spearman_iou_vs_abs_error |
|---|---|---|---|---|---|---|---|
| pds | cedar_apple_rust | deeplabv3plus_r34 | 0.234 | 0.229 | 0.018 | 0.965 | -0.222 |
| pds | soybean_bacterial_blight | deeplabv3plus_r34 | 1.600 | 1.597 | 0.261 | 1.000 | -0.072 |
| pds | wheat_stripe_rust | deeplabv3plus_r34 | 1.954 | 2.026 | 0.414 | 0.980 | -0.097 |
| pds | cedar_apple_rust | linknet_r18 | 0.392 | 0.403 | 0.027 | 1.072 | -0.363 |
| pds | soybean_bacterial_blight | linknet_r18 | 1.845 | 1.842 | 0.466 | 1.026 | 0.060 |
| pds | wheat_stripe_rust | linknet_r18 | 2.631 | 2.739 | 0.623 | 0.997 | -0.015 |
| pds | cedar_apple_rust | segformer_b2 | 0.226 | 0.201 | 0.021 | 0.986 | -0.335 |
| pds | soybean_bacterial_blight | segformer_b2 | 1.542 | 1.517 | 0.271 | 0.998 | -0.057 |
| pds | wheat_stripe_rust | segformer_b2 | 1.947 | 1.892 | 0.265 | 1.017 | -0.085 |
| pds | cedar_apple_rust | unet_r34 | 0.240 | 0.227 | 0.014 | 0.990 | -0.332 |
| pds | soybean_bacterial_blight | unet_r34 | 1.567 | 1.621 | 0.243 | 1.001 | 0.019 |
| pds | wheat_stripe_rust | unet_r34 | 2.005 | 1.975 | 0.268 | 0.970 | -0.036 |
| rice | rice_bacterial_blight | deeplabv3plus_r34 | 4.623 | 4.841 | 1.007 | 1.013 | -0.252 |
| rice | rice_blast | deeplabv3plus_r34 | 3.134 | 3.206 | 0.392 | 0.988 | -0.559 |
| rice | rice_brown_spot | deeplabv3plus_r34 | 0.975 | 0.935 | 0.027 | 0.970 | -0.476 |
| rice | rice_bacterial_blight | linknet_r18 | 4.551 | 4.600 | 1.081 | 1.023 | -0.184 |
| rice | rice_blast | linknet_r18 | 3.025 | 3.204 | 0.463 | 0.992 | -0.611 |
| rice | rice_brown_spot | linknet_r18 | 1.103 | 1.077 | 0.028 | 1.008 | -0.535 |
| rice | rice_bacterial_blight | segformer_b2 | 4.134 | 4.117 | 0.888 | 1.005 | -0.331 |
| rice | rice_blast | segformer_b2 | 2.610 | 2.609 | 0.392 | 1.010 | -0.548 |
| rice | rice_brown_spot | segformer_b2 | 0.844 | 0.838 | 0.022 | 0.987 | -0.491 |
| rice | rice_bacterial_blight | unet_r34 | 4.511 | 4.663 | 0.867 | 0.996 | -0.353 |
| rice | rice_blast | unet_r34 | 3.238 | 2.975 | 0.397 | 1.000 | -0.539 |
| rice | rice_brown_spot | unet_r34 | 1.122 | 1.046 | 0.028 | 0.989 | -0.534 |

## Transfer by target source collection

leaf_missed / background_called_leaf / leaf_area_ratio: per-image medians, averaged over fits.

| source_dataset | target_dataset | model | target_source | n_images | MAE | leaf_IoU | leaf_missed_median | background_called_leaf_median | leaf_area_ratio_median | no_leaf_share |
|---|---|---|---|---|---|---|---|---|---|---|
| pds | rice | source_mean_constant | D1_field_300px | 190 | 14.14 |  |  |  |  |  |
| pds | rice | source_mean_constant | D2_whitebg_DSC | 80 | 10.14 |  |  |  |  |  |
| pds | rice | source_mean_constant | D3_whitebg_other | 136 | 19.12 |  |  |  |  |  |
| rice | pds | source_mean_constant | pds | 240 | 13.23 |  |  |  |  |  |
| pds | rice | deeplabv3plus_r34 | D1_field_300px | 190 | 11.96 ± 1.54 | 0.23 | 0.84 | 0.00 | 0.20 | 0.10 |
| pds | rice | deeplabv3plus_r34 | D2_whitebg_DSC | 80 | 10.84 ± 4.09 | 0.42 | 0.61 | 0.01 | 0.48 | 0.03 |
| pds | rice | deeplabv3plus_r34 | D3_whitebg_other | 136 | 23.78 ± 3.77 | 0.16 | 0.60 | 0.23 | 3.42 | 0.00 |
| pds | rice | linknet_r18 | D1_field_300px | 190 | 13.57 ± 1.58 | 0.14 | 0.96 | 0.00 | 0.05 | 0.21 |
| pds | rice | linknet_r18 | D2_whitebg_DSC | 80 | 27.81 ± 6.46 | 0.35 | 0.64 | 0.00 | 0.39 | 0.07 |
| pds | rice | linknet_r18 | D3_whitebg_other | 136 | 21.03 ± 3.88 | 0.26 | 0.47 | 0.05 | 1.31 | 0.00 |
| pds | rice | regressor_r34 | D1_field_300px | 190 | 8.91 ± 1.42 |  |  |  |  |  |
| pds | rice | regressor_r34 | D2_whitebg_DSC | 80 | 10.60 ± 3.01 |  |  |  |  |  |
| pds | rice | regressor_r34 | D3_whitebg_other | 136 | 24.44 ± 2.79 |  |  |  |  |  |
| pds | rice | segformer_b2 | D1_field_300px | 190 | 9.92 ± 2.74 | 0.50 | 0.42 | 0.01 | 0.63 | 0.01 |
| pds | rice | segformer_b2 | D2_whitebg_DSC | 80 | 16.75 ± 6.01 | 0.91 | 0.04 | 0.00 | 0.98 | 0.00 |
| pds | rice | segformer_b2 | D3_whitebg_other | 136 | 13.26 ± 2.00 | 0.90 | 0.03 | 0.01 | 1.04 | 0.00 |
| pds | rice | unet_r34 | D1_field_300px | 190 | 13.86 ± 2.03 | 0.16 | 0.94 | 0.00 | 0.09 | 0.25 |
| pds | rice | unet_r34 | D2_whitebg_DSC | 80 | 29.56 ± 13.70 | 0.45 | 0.52 | 0.01 | 0.60 | 0.05 |
| pds | rice | unet_r34 | D3_whitebg_other | 136 | 24.50 ± 3.66 | 0.16 | 0.65 | 0.13 | 2.06 | 0.01 |
| rice | pds | deeplabv3plus_r34 | pds | 240 | 6.03 ± 1.38 | 0.73 | 0.03 | 0.06 | 1.19 | 0.00 |
| rice | pds | linknet_r18 | pds | 240 | 7.70 ± 1.20 | 0.53 | 0.24 | 0.04 | 0.95 | 0.00 |
| rice | pds | regressor_r34 | pds | 240 | 9.42 ± 1.66 |  |  |  |  |  |
| rice | pds | segformer_b2 | pds | 240 | 6.08 ± 1.50 | 0.77 | 0.02 | 0.05 | 1.18 | 0.00 |
| rice | pds | unet_r34 | pds | 240 | 7.15 ± 1.92 | 0.64 | 0.16 | 0.02 | 0.95 | 0.00 |

