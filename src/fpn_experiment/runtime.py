import importlib.metadata
import os
import platform
import random
import subprocess
import sys
import numpy as np
import torch


def configure(device, seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resolved = torch.device(device)
    if resolved.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU/CUDA are supported")
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Install a CUDA PyTorch build or explicitly use --device cpu.")
        resolved = torch.device("cuda", resolved.index or 0)
        torch.cuda.set_device(resolved)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if resolved.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return str(resolved)


def environment(device):
    versions = {}
    for package in ("torch", "torchvision", "numpy", "Pillow", "matplotlib", "tqdm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    driver = None
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    cuda = torch.device(device).type == "cuda"
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                processor=platform.processor(), versions=versions,
                device=device, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                driver=driver, cuda_available=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(torch.device(device)) if cuda else None,
                vram_bytes=torch.cuda.get_device_properties(torch.device(device)).total_memory if cuda else None,
                torch_threads=torch.get_num_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))
