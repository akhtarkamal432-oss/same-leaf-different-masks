# Computational cost and runtime protocol

This extension measures cost; it does not create a new predictive baseline method.
Pair cost with severity MAE, RMSE, coverage, lesion IoU/Dice and leaf IoU.

## Static architecture measurements

All counts come from the actual saved architecture and weights of the predetermined
PDS fold-0 seed-42 checkpoint for each model. Selection is independent of test rank.
Architecture cost does not need to be measured 15 times for identical architectures.
The loss ablation changes no inference architecture; it has the same parameter and
operation counts. CUDA runtime is measured for the representative checkpoints only.

| Field | Definition |
|---|---|
| `parameters_m` | All model parameters, including encoder and head, in millions |
| `trainable_parameters` | Parameters whose `requires_grad` flag is true when loaded |
| `fp32_parameter_mib` | Tensor bytes of parameters / 2^20, with FP32 stored weights |
| `buffer_mib` | Tensor bytes of buffers / 2^20 |
| `checkpoint_file_mib` | Full training checkpoint, which includes optimizer state; **not** deployment model size |
| `gmacs_linear_algebra` | Counted convolution, linear, matrix multiplication, einsum and attention matrix multiply–accumulates / 10^9 |
| `traced_gflops_fma1` | fvcore supported-operation estimate, one multiply–add counted as one operation |
| `traced_gflops_fma2` | Same estimate, plus one operation for each counted MAC; scalar normalization/interpolation counts are unchanged |
| `unsupported_ops` | Operator names and occurrences the profiler could not count |

Count batch 1, RGB, 640×640 for the main benchmark and 512×512 for supplementary
paper context. Report these resolutions explicitly. The latter does not establish
512-resolution accuracy. Do not scale Transformer FLOPs by image area alone.

The forward wrapper includes full input-resolution logits interpolation for
SegFormer. Postprocessing, argmax and severity reduction are excluded from static
network counts. The regression model has one scalar output; segmentation has three
semantic classes. Architectural/head differences matter when comparing published
parameter counts.

`fvcore` is an estimator, not an exact instruction counter. Its default operator
coverage omits or does not support some pooling, pointwise, nonlinear and softmax
operations. All five tested model families have some unsupported operators under
the pinned environment. Thus use the explicitly scoped GMAC count as the primary
arithmetic workload measure and label the two GFLOP columns as **partial traced
estimates**, with the operator reports in the supplement. Do not label these totals
as complete FLOPs. The added scaled-dot-product-attention handler counts QKᵀ and AV
only, and rejects unhandled broadcasting/grouped-head shapes. It does not invent a
softmax cost. Do not multiply the entire fvcore total by two.

## Measured GPU efficiency

- One fresh Python worker per architecture, single visible CUDA GPU; no training job
  should share that GPU during measurement.
- Pinned project libraries; new dependency fvcore 0.1.5.post20221221.
- Eager inference mode, contiguous NCHW, FP32 stored parameters. Measure FP32 and
  BF16 autocast separately. Autocast enters/exits each request, matching per-batch
  usage; conversion work inside forward is included.
- TF32 off for both matmul and cuDNN. cuDNN autotuning off; deterministic algorithms
  in warning mode, matching the original reproducibility policy.
- CPU intra-op threads fixed to one for host-side timing. Record Python, package,
  CUDA, device, driver, power/temperature/utilization/clock snapshots.
- 30 warmup calls, 100 timed requests per trial, three trials, batch 1 and batch 4.
- CUDA events measure forward GPU time; explicit synchronization brackets isolated
  requests. Save median and p95 plus every sample. Also save synchronized host-wall
  request times, which include Python launch overhead.
- Throughput is a separate continuous 100-batch window per trial, with no per-batch
  synchronization. Report images/second from synchronized total wall time; save
  mean/SD across three windows. Batch throughput is not batch-1 response latency.
- Save peak allocated and reserved GPU memory, plus incremental allocated peak over
  model+input baseline. Reset peaks after warmup. Values cover PyTorch allocator
  tensors, not total board memory or energy. OOM is a reported result, not a smaller
  automatically chosen batch.

Model-only timing excludes input preparation/transfer and postprocessing. A second
measurement starts from an already decoded RGB image and includes letterboxing,
normalization, upload, inference, native-resolution restoration, argmax and CPU
severity output. It excludes disk decode, loading weights, GT access and output
serialization. The same first four sorted IDs per disease (24 images) are used
for every model, without error-based selection. Record native dimensions.

The existing accuracy leaderboard used BF16. BF16 accuracy–latency plots therefore
form the main runtime comparison. FP32 rows are supplementary cost measurements;
do not claim independently measured FP32 accuracy. No compile, quantization,
TensorRT or hardware energy claim is made. Training checkpoint elapsed times are
per invocation and are not presented as complete training GPU-hours.

## Comparing with papers

Match model variant, decoder/head, labels, input resolution, counted operators and
FMA convention before comparing arithmetic counts. To compare speed directly,
rerun the paper implementation on the same GPU/software, precision, batch size and
timing scope. A 5090 speed cannot establish algorithmic speedup over a paper using
a different GPU. Big-O alone is not a useful ranking of these fixed deployed models.

Primary references:

- fvcore counting conventions and supported operations:
  https://github.com/facebookresearch/fvcore/blob/main/fvcore/nn/flop_count.py
- PyTorch warmup/synchronization and benchmark scope:
  https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html
- CUDA events and allocator memory APIs used by the installed PyTorch version:
  https://docs.pytorch.org/docs/2.9/generated/torch.cuda.Event.html
  https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.max_memory_allocated.html

