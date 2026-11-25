# Focused literature review and benchmark protocol

> Note added 20 November 2026: this file was written before the experiments. The protocol
> below is the one that was run. The results, and the literature comparison as finally
> reported, are in the paper source (`../paper/`) and the result folders listed in `../README.md`.

Prepared 4 October 2026. This is a focused primary-source review, not an exhaustive systematic review. Published scores below are context, not results reproduced by this project.

## What the literature contributes

| Source | Relevant evidence | Decision for this project |
|---|---|---|
| Zhao et al., **Plant Disease Segmentation Networks for Fast Automatic Severity Estimation Under Natural Field Scenarios**, Agriculture, 2025. [Paper](https://doi.org/10.3390/agriculture15060583) | PDSNets modifies LinkNet/ResNet18 for fast three-class segmentation and lesion-to-leaf-area severity estimation. The field dataset covers soybean bacterial blight, wheat stripe rust and cedar apple rust. | Retain this task and dataset. Use standard LinkNet-R18 as a lightweight baseline. It is **not** an implementation of the paper's modified PDSNet variants. Different splits, losses and hardware prevent direct score/speed superiority claims. |
| Li et al., **A Copy Paste and Semantic Segmentation-Based Approach for the Classification and Assessment of Significant Rice Diseases**, Plants, 2022. [Paper](https://doi.org/10.3390/plants11223174) | Provides rice disease images with labels distinguishing background, healthy tissue and disease regions; studies augmentation and segmentation for disease assessment. | Use the original rice images as a second severity benchmark. Do not count duplicate severity-folder copies as new images. Collapse disease-specific lesion IDs to one lesion class while retaining disease metadata. |
| Wei et al., **A Large-Scale In-the-wild Dataset for Plant Disease Segmentation**, Scientific Data 13, 205, 2026. [Paper](https://doi.org/10.1038/s41597-025-06513-4), [data v7](https://zenodo.org/records/17719108) | The journal version describes 7,774 diseased images; older releases/readmes report different sizes. The paper explicitly states that leaf boundaries are not annotated. | Optional lesion-only robustness/pretraining resource. Do not call lesion/image area “leaf severity.” The downloader pins v7; this release does not include a PlantSeg trainer/importer. |
| Ronneberger et al., **U-Net: Convolutional Networks for Biomedical Image Segmentation**, 2015. [Paper](https://arxiv.org/abs/1505.04597) | Encoder–decoder segmentation with skip connections supplies a useful small-data architecture baseline. | Use an ImageNet-pretrained ResNet34 encoder in the SMP implementation; this is a modern implementation variant, not a literal reproduction of the original biomedical model. |
| Chen et al., **Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation**, ECCV 2018. [Paper](https://arxiv.org/abs/1802.02611) | DeepLabV3+ combines multiscale atrous context with a decoder to recover detail. | Compare DeepLabV3+-R34 with U-Net-R34 to control encoder family, and retain an optional R50 variant matching your earlier choice. |
| Xie et al., **SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers**, NeurIPS 2021. [Paper](https://arxiv.org/abs/2105.15203) | Hierarchical Transformer features and an MLP decoder offer a different segmentation family. | Use B2 with the explicit [ImageNet encoder checkpoint](https://huggingface.co/nvidia/mit-b2), not the ADE20K-finetuned checkpoint. Save architecture and environment with every run. |

## Dataset contracts verified against downloads

- **PDS, Kaggle version 7:** only `Dataset/<disease>/*.jpg` paired with `*_label.png`; 240 pairs. Exclude `OriginalData`, background-replaced images and other derived files. Source grayscale labels: 0 background, 127 healthy, 255 lesion.
- **Rice, Kaggle version 1:** only `RiceLeafDisease/{b150,bb150,bs150}/JPEGImages` paired with the same stem in `SegmentationClass`; 450 pairs. Preserve indexed PNG values. For all three folders, 0=background and 1=healthy. Lesion IDs are 3 for blast (`b150`), 4 for bacterial blight (`bb150`), and 2 for brown spot (`bs150`). Ignore `SegmentationClass2` and all duplicated severity subfolders.
- Canonical masks for both datasets: 0 background, 1 healthy, 2 lesion. Value 255 is reserved exclusively for ignored padding added by this project.
- PDS metadata identifies CC BY-NC 4.0. Rice metadata reports an unspecified license; review the source terms before redistributing its data. This package contains code, not the datasets.
- All 690 original image–mask pairs were checked for shape agreement and expected label values during package validation.
- An additional pixel-identity audit found **22 rice image pairs (44 records) with conflicting masks**. The default clean benchmark excludes all 44 pending annotation review: **240 PDS + 406 rice = 646 records**. `source_manifest.csv` preserves all 690 records; `annotation_conflicts.csv` identifies the conflicts. `--conflict-policy group` retains conflicting records in the same fold for a separately reported sensitivity analysis. It does not resolve which annotation is correct.

## Prespecified experiment matrix

| Track | Models/variants | Purpose |
|---|---|---|
| Constant controls | Global mean, global median, disease mean, disease median | Quantify how much image evidence adds. Disease-specific controls assume the disease label is already known. |
| Direct severity | ResNet34 regression | Tests whether pixel supervision is needed for accurate severity on these splits. Uses the same images/splits and ImageNet pretraining. |
| Main segmentation | U-Net-R34, DeepLabV3+-R34, LinkNet-R18, SegFormer-B2 | Compare decoder/context/family choices. LinkNet uses R18 for a lightweight trade-off; Transformer vs CNN is not a decoder-only ablation. |
| Optional capacity | U-Net++-R34, DeepLabV3+-R50 | Check stronger decoders/capacity only after the main protocol is frozen. |
| Loss ablation | U-Net-R34: CE+Dice versus CE+Dice+severity consistency | Isolate whether matching lesion/leaf area improves the downstream ratio. A hypothesis to test, not a demonstrated or claimed novel method. |
| External transfer | PDS-trained checkpoint → all rice; rice-trained checkpoint → all PDS | Same three semantic labels, unseen crop/disease/domain. Evaluate each source fold/seed separately; source runs are not independent target test samples. No target tuning. |

The default benchmark has 2 datasets × 5 models × 5 folds × 3 seeds = **150 training runs**. Start with one U-Net development run. The loss ablation adds runs deliberately; do not immediately spend compute on every optional combination.

## Partitioning and leakage controls

One immutable manifest supplies every run. Five group-aware folds are stratified by dataset and disease. For test fold f, validation is (f+1) mod 5; the other three folds train the model. This is approximately 60/20/20 and may not be perfectly balanced because groups are preserved. The same folds serve every model and seed.

Conflicting annotations for pixel-identical images are excluded by default; identical image-and-mask pairs are deduplicated. Pixel-identical records retained for sensitivity analysis are grouped even across datasets. Within each dataset/disease, pHash candidates at distance ≤8 are also grouped conservatively; candidates through distance 12 are written for manual inspection. Transitive grouping may merge larger clusters. These are duplicate-control heuristics, **not a guarantee of distinct plants, leaves or sessions**. Add known biological/source IDs through `--groups-csv`; supply `sample_id,group` columns. Freeze the reviewed manifest before final runs.

The downloaded archives include already-selected published images. Benchmark conclusions are limited by their selection and annotation processes. Grouped splits do not create geographic or acquisition-session independence when metadata is unavailable.

## Training controls

- Same size (640), augmentation policy, loss class weights, epoch ceiling and checkpoint criterion for the main segmentation comparison.
- CNN learning rate 1e-4; SegFormer 6e-5, inherited as a fixed architecture-specific choice from the earlier notebook. This is a fixed baseline budget, not an equal-effort hyperparameter search or proof that each model is optimally tuned.
- AdamW, cosine schedule, 100 epoch ceiling, patience 20. BF16 on CUDA. Microbatch 4, two accumulation steps. Gradient accumulation does not make BatchNorm behave like a true batch of eight.
- Only area-preserving flips/90° rotations plus modest brightness/contrast are used. This keeps the direct regressor's original severity target valid; future crop augmentation must recompute the correct target and track source groups.
- Validation penalized severity MAE selects checkpoints by default. `select_metric: lesion_iou` is supported for segmentation as a separately named, prespecified ablation, not selected after seeing test scores.
- `ce_dice_severity` adds L1 between differentiable predicted and GT lesion/leaf ratios on the same transformed valid support. Its weight is a tunable development parameter, not guaranteed to improve test performance.
- Seeded augmentation depends on sample and epoch, independent of worker scheduling. Torch deterministic algorithms use warning mode because some operations may lack deterministic CUDA implementations; bitwise reproducibility across hardware/builds is not promised.

## Evaluation definitions

Prediction logits are cropped to remove added padding and resized to the original image geometry before argmax. Ground truth uses the native canonical mask. No predicted area outside the restored image contributes. Severity is 100 × lesion pixels / (healthy+lesion pixels). It describes visible annotated leaf tissue, not hidden tissue, whole-plant disease burden, diagnosis certainty or physical area corrected for perspective.

Primary severity reports: MAE, RMSE and signed bias in **percentage points**, R², prediction coverage, and disease-wise results. A no-leaf output yields no severity prediction. Valid-only MAE is accompanied by penalized MAE, assigning failed predictions max(s,100−s), the maximum possible absolute error at that ground truth. Primary checkpoint selection and ranking use penalized MAE. Always show coverage.

Segmentation reports: pooled lesion IoU/Dice, image-macro lesion IoU, healthy/background IoU, and whole-leaf IoU where leaf is healthy ∪ lesion. A class absent in both GT and prediction has undefined IoU and is omitted from image-macro averaging; report counts/context when studying healthy images. The supplied datasets do not establish performance on a representative healthy/no-leaf deployment distribution.

Five-fold predictions are pooled **within each seed** to calculate out-of-fold R²; fold R² values are not naively averaged. Summary tables show mean and sample SD across seeds. Group bootstrap intervals are conditional on fixed predictions and average absolute errors over seeds before resampling groups. They do not capture all training/selection uncertainty. Avoid a five-fold Wilcoxon significance claim or treating millions of pixels as independent observations.

No paper numbers are inserted as newly measured results. Run the same pipeline locally to generate the benchmark. Preserve per-image predictions to analyze the segmentation/severity ranking disagreement observed in your original notebook.

## Sensible research progression

1. Reproduce a stable U-Net baseline and inspect both annotations and worst predictions.
2. Run the same benchmark on PDS and rice separately; compare direct regression with segmentation-derived severity.
3. Test the severity-consistency ablation and quantify numerator versus denominator errors using saved masks.
4. Measure external transfer without target calibration. A larger model is useful only if it improves this task at an acceptable cost.
5. Before making deployment claims, add independent real-field data, healthy leaves, ambiguous lesions and explicit leaf/source identities. PlantSeg can test lesion localization, but needs independently annotated leaf masks for a comparable severity benchmark.

## Runtime references

- [PyTorch 2.7 Blackwell and CUDA 12.8 support](https://pytorch.org/blog/pytorch-2-7/)
- [Official paired PyTorch/torchvision installation commands](https://pytorch.org/get-started/previous-versions/): this project pins torch 2.9.1 and torchvision 0.24.1 from the CUDA 12.8 index.
