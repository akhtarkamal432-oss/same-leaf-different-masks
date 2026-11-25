# Software validation: 4 October 2026

> Note added 20 November 2026: this file records the checks made before any GPU run. The items
> under "Still requires your GPU machine" were completed afterwards on one RTX 5090; the
> results are in `runs/` and are summarised in `../README.md`.

This project was exercised in a CPU environment with torch 2.9.1+cpu,
torchvision 0.24.1+cpu, segmentation-models-pytorch 0.5.0, transformers 4.51.3,
timm 1.0.15, NumPy 1.26.4 and the other pinned direct dependencies.

## Passed

1. **Eight correctness tests**: severity denominator, ignored padding, no-leaf
   predictions and coverage, native-resolution restoration, finite loss gradients
   with padding ignored, whole-leaf IoU, partition overlap rejection, indexed PNG
   preservation, and bootstrap handling of repeated seeds. Some tests cover more
   than one assertion.
2. **All seven model constructors and forward passes**, using a batch of two
   64 × 64 inputs and no pretraining: U-Net-R34, U-Net++-R34, DeepLabV3+-R34,
   DeepLabV3+-R50, LinkNet-R18, SegFormer-B2 and ResNet34 regression.
3. **Actual pretrained downloads and forward passes** for U-Net-R34 and
   `nvidia/mit-b2` SegFormer-B2. Both models were rebuilt from saved architecture
   information and restored without requesting pretrained weights again. The
   SegFormer decoder is newly initialized, as expected for ImageNet-only encoder
   initialization; it must be trained on this task.
4. **Real dataset import**: all 690 source pairs decoded; source labels and shapes
   checked; 22 contradictory annotation pairs detected; 646-record primary
   manifest created with group-preserving five-fold assignments.
5. **End-to-end benchmark orchestration on real PDS images**: one-epoch CPU runs
   at 64 × 64, fold 0, seed 7, for U-Net with CE+Dice, U-Net with
   CE+Dice+severity consistency, and the direct regressor. This exercised finite
   backward passes, gradient accumulation, validation selection, checkpoint
   serialization/reload, native-resolution held-out evaluation, per-image CSVs,
   baseline generation and combined benchmark summarization. An earlier rice
   regression training smoke test also completed.
6. **Result preservation**: rerunning the completed benchmark performed checked
   no-ops. Attempting to resume with a changed epoch configuration was rejected.
7. **Prediction and diagnostics**: single-image segmentation and regression JSON
   outputs, segmentation mask/overlay output, severity plots and worst-case panels.
8. **Versioned rice downloader**: the public version-1 URL was downloaded through
   the packaged downloader, passed the expected SHA-256 check and extracted
   successfully. The larger PDS archive was also downloaded, hashed and imported.
9. **Complete constant-control evaluation**: all five held-out folds for both
   primary datasets. Measured results and per-image predictions are bundled under
   `audits/`, with interpretation in `CONSTANT_BASELINES.md`.

## Still requires your GPU machine

- Run `scripts/setup.sh` and its real CUDA/BF16 forward/backward check on the RTX 5090.
- Confirm memory use and an appropriate batch size at the actual 640 × 640 input size.
- Train the pretrained models to the fixed stopping rule and run the full benchmark.
- Measure latency, throughput and memory using `benchmark_speed.py`.
- Review all annotation conflicts and near-duplicate candidates, preferably with
  biological/source metadata and domain expertise.

No full neural-model accuracy result, convergence claim, GPU throughput measurement
or RTX 5090 memory-fit guarantee is implied by these software checks. The tiny
random-initialization CPU smoke runs are not research benchmark results and their
checkpoints are deliberately not shipped. The optional PlantSeg download/import
was not executed; no PlantSeg severity pipeline is claimed.

The GPU setup installs pinned direct dependencies into a new local `.venv`, runs
`pip check`, and writes the complete installed freeze to `environment.lock.txt`.
That generated freeze should accompany your final experiments.
