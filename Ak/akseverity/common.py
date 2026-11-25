from __future__ import annotations
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache" / "matplotlib"))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean_json(obj), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_config(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def seed_everything(seed, deterministic=True):
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def provenance():
    import torch
    from importlib.metadata import version, PackageNotFoundError
    versions = {}
    for name in ["torch", "torchvision", "segmentation-models-pytorch", "transformers",
                 "numpy", "Pillow", "scikit-learn", "timm"]:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    source = {str(p.relative_to(ROOT)): digest(p) for p in ROOT.rglob("*.py")
              if not any(x in p.parts for x in [".venv", "data", "runs", "cache"])}
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages=versions, torch_cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                code_sha256=object_digest(source), source_files=source)
