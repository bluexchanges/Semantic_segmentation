"""Interpolation math shared by model and evaluation."""
import torch
from torch.nn import functional as F


def resize_bilinear(x, size):
    # CUDA bilinear backward lacks a guaranteed deterministic implementation.
    # CPU copies preserve autograd, align_corners=False and float32. The shared
    # policy is recorded before both modes; evaluation uses the same backend.
    device = x.device
    if x.is_cuda and torch.are_deterministic_algorithms_enabled():
        return F.interpolate(x.cpu(), size=size, mode="bilinear",
                             align_corners=False).to(device)
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def cross_entropy_sum(logits, target):
    # Keep the exact CE objective and autograd with a deterministic CPU
    # reduction rather than disabling strict CUDA determinism.
    if logits.is_cuda and torch.are_deterministic_algorithms_enabled():
        logits, target = logits.cpu(), target.cpu()
    return F.cross_entropy(logits, target, ignore_index=255, reduction="sum")
