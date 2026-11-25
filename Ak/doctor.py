"""Fail early on an incompatible torch/GPU build; writes the actual environment."""
from akseverity.common import ROOT, provenance, write_json
import torch


def main():
    info = provenance()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Verify nvidia-smi and the CUDA 12.8 torch wheel.')
    major, minor = torch.cuda.get_device_capability()
    info['compute_capability'] = [major, minor]
    info['compiled_architectures'] = torch.cuda.get_arch_list()
    # Run actual forward + backward operations, including a convolution.
    x = torch.randn(2, 3, 64, 64, device='cuda', requires_grad=True)
    conv = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = conv(x).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    info['cuda_forward_backward'] = 'passed'
    info['vram_gib'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
    write_json(ROOT / 'environment.json', info)
    print(f"GPU: {info['gpu']} | capability {major}.{minor} | {info['vram_gib']:.1f} GiB")
    print(f"torch {torch.__version__} | wheel CUDA {torch.version.cuda} | BF16 forward/backward passed")


if __name__ == '__main__':
    main()
