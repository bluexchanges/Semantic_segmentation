"""Resolved baseline configuration; independent of the tensor runtime."""
import math

MODES = ("head_only", "full_finetune")
SEEDS = (42, 43, 44)


def baseline_config(mode="head_only", seed=42):
    cfg = dict(mode=mode, seed=seed, split_seed=42, num_classes=7, image_size=320,
               batch_size=8, drop_last=False, max_epochs=50, patience=10,
               min_delta=0.001, head_type="fpn", head_lr=1e-3, backbone_lr=1e-4,
               weight_decay=1e-4, betas=[0.9, 0.999], eps=1e-8, eta_min=0.0,
               precision="float32", amp=False, gradient_accumulation=1,
               gradient_clipping=None, pretrained_weights="IMAGENET1K_V1",
               num_workers=0, deterministic=True,
               loss_backend="cpu_cross_entropy_when_cuda_deterministic",
               resize_backend="bilinear_cpu_autograd_when_cuda_deterministic")
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    if cfg["mode"] not in MODES:
        raise ValueError("Unknown mode")
    if cfg["seed"] not in SEEDS:
        raise ValueError("Baseline seed must be 42, 43 or 44")
    for key in ("max_epochs", "patience", "batch_size", "image_size"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not math.isfinite(cfg["min_delta"]) or cfg["min_delta"] < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    for key in ("head_lr", "backbone_lr", "eps"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    fixed = dict(split_seed=42, num_classes=7, image_size=320, batch_size=8,
                 drop_last=False, head_type="fpn", precision="float32", amp=False,
                 gradient_accumulation=1, gradient_clipping=None,
                 head_lr=1e-3, backbone_lr=1e-4, weight_decay=1e-4,
                 patience=10, min_delta=0.001, eps=1e-8, eta_min=0.0,
                 pretrained_weights="IMAGENET1K_V1", deterministic=True,
                 loss_backend="cpu_cross_entropy_when_cuda_deterministic",
                 resize_backend="bilinear_cpu_autograd_when_cuda_deterministic")
    for key, value in fixed.items():
        if cfg.get(key) != value:
            raise ValueError(f"Baseline requires {key}={value!r}")
    if tuple(cfg["betas"]) != (0.9, 0.999):
        raise ValueError("Baseline requires betas=(0.9, 0.999)")
    if cfg.get("num_workers", 0) != 0:
        raise ValueError("This implementation uses num_workers=0 for epoch-exact resume")


def run_plan():
    return [baseline_config(mode, seed) for seed in SEEDS for mode in MODES]
