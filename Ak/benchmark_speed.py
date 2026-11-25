"""Measure GPU model-only batch-1 latency and configurable batch throughput after warmup."""
import argparse
from pathlib import Path
import numpy as np
import torch
from akseverity.common import write_json, provenance
from akseverity.models import build_model
from akseverity.evaluation import autocast_context


@torch.inference_mode()
def time_model(model, size, batch, precision, warmup=30, repeats=100):
    x = torch.randn(batch, 3, size, size, device='cuda')
    with autocast_context(torch.device('cuda'), precision):
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(repeats):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(); model(x); end.record(); end.synchronize()
            samples.append(start.elapsed_time(end))
    return dict(batch_size=batch, median_batch_ms=float(np.median(samples)),
                p95_batch_ms=float(np.quantile(samples, .95)),
                throughput_images_per_second=float(1000 * batch / np.mean(samples)),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU required for this timing script.')
    c = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    m = build_model(c['model_name'], False, c['architecture']).cuda().eval()
    m.load_state_dict(c['model_state'])
    result = dict(model=c['model_name'], parameters=sum(p.numel() for p in m.parameters()),
        input_size=c['config']['image_size'], precision=c['config']['amp'], environment=provenance(),
        batch1=time_model(m, c['config']['image_size'], 1, c['config']['amp']),
        throughput=time_model(m, c['config']['image_size'], a.batch_size, c['config']['amp']),
        scope='Model forward only. Excludes disk I/O, resizing, transfer, native-resolution restoration, and serialization.')
    write_json(a.out, result); print(result['batch1']); print(result['throughput'])


if __name__ == '__main__':
    main()
