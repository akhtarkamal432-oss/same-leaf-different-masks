# Literature context for the paper

Checked against primary publications on 5 October 2026. This is a focused review,
not a systematic review. Numbers below are **reported by the authors**, not measured
by this extension. No paper score is inserted into the local accuracy leaderboard.

## Most relevant task references

**Zhao et al. (2025), Plant Disease Segmentation Networks for Fast Automatic
Severity Estimation Under Natural Field Scenarios. Agriculture 15(6), 583.**
https://doi.org/10.3390/agriculture15060583

Direct task/dataset reference: field soybean bacterial blight, wheat stripe rust
and cedar apple rust, lesion-to-leaf severity, and modified LinkNet/ResNet18 PDSNet
variants. Your standard SMP LinkNet-R18 is a baseline, not a reproduction of those
modified networks. Cite the dataset and task connection. A head-to-head PDSNet
claim requires a verified implementation evaluated under your locked protocol.
Do not infer their parameter count or speed from your LinkNet results.

**Li et al. (2022), A Copy Paste and Semantic Segmentation-Based Approach for the
Classification and Assessment of Significant Rice Diseases. Plants 11(22), 3174.**
https://doi.org/10.3390/plants11223174

Table 4 reports RSegformer at **14.36 M parameters, 26.13 G reported FLOPs and
85.38% mIoU**; its SegFormer-B2 comparison reports **27.48 M, 62.45 G and 84.93%**.
Section 3.1 uses 512×512 training inputs and a Quadro RTX5000. The paper uses
disease-specific lesion labels and copy-paste augmentation; your benchmark merges
lesion types and excludes conflicting annotations. Its mIoU is not your lesion IoU
or severity MAE. The precise Table-4 counting convention/scope is not established
here; the numbers remain contextual even with a 512-input profile.

## Related efficiency-focused segmentation reference

**Lightweight rice leaf spot segmentation model based on improved DeepLabv3+
(2025), Frontiers in Plant Science.**
https://doi.org/10.3389/fpls.2025.1635302

Section 2.4.2 specifies 512×512 inputs. Table 9 reports the modified
MMPC-DeepLabv3+ model at **3.556 M parameters, 9.695 G reported FLOPs and 81.23%
mIoU**. It uses five semantic labels and a 9:1 split, so it is neither the same
three-class task nor the same evaluation protocol as this project. Counting
convention remains to be aligned before a direct arithmetic-cost claim.

## What would make the paper stronger

Your current evidence supports a carefully controlled empirical benchmark. A
credible contribution could connect the following findings rather than simply
asserting that one standard network ranks first:

1. A reproducible audit of duplicate/conflicting source annotations, with explicit
   inclusion rules and released image IDs, fold assignments and code.
2. The distinction between severity-ratio accuracy and lesion-localization quality,
   including numerator/denominator error analysis and paired uncertainty.
3. Cross-crop/disease transfer evaluated without target fine-tuning or model selection.
4. A prespecified loss ablation and measured accuracy–cost trade-offs. A simple
   severity loss is a testable design choice, not automatically a novel contribution.

High R² on two small in-dataset cohorts alone cannot establish publication readiness,
new-method novelty, independent-field generalization or state of the art. Report
all fixed experiments, including negative findings. Future changes motivated by
these test results are exploratory; reserve independent data for confirmation.

The new paper tables deliberately separate literature context from measurements.
For a strong external-method comparison, obtain the authors' implementation,
check its version and label assumptions, then train/profile it under the same
protocol. This package implements no guessed PDSNet, RSegformer or MMPC architecture.

