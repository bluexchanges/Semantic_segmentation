"""Semantic-only Panoptic FPN R50, loaded from the official Detectron2 checkpoint.

Backbone follows MSRA stride-in-1x1 and FrozenBN, not torchvision's default v1.5.
RPN/ROI instance heads and the COCO semantic classifier are intentionally omitted.
"""
from collections import OrderedDict
from pathlib import Path
import pickle
import re

from .paths import ROOT
from .pretrained import MODEL_PATH, verify_assets
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.ops.misc import FrozenBatchNorm2d
from fpn_experiment.model import ResNet18FPN
from fpn_experiment.numerics import resize_bilinear


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, 256, 1) for c in (256, 512, 1024, 2048))
        self.smooth = nn.ModuleList(nn.Conv2d(256, 256, 3, padding=1) for _ in range(4))

    def forward(self, features):
        results = [None] * 4
        top = self.lateral[3](features[3])
        results[3] = self.smooth[3](top)
        for level in (2, 1, 0):
            top = self.lateral[level](features[level]) + F.interpolate(
                top, size=features[level].shape[-2:], mode="nearest")
            results[level] = self.smooth[level](top)
        return results


class SemanticBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 128, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(32, 128)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.norm(self.conv(x)))


class SemanticHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fpn = Pyramid()
        self.branches = nn.ModuleList(nn.ModuleList(
            SemanticBlock(256 if step == 0 else 128) for step in range(max(1, level)))
            for level in range(4))
        self.classifier = nn.Conv2d(128, 7, 1)
        nn.init.normal_(self.classifier.weight, std=.001)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, features):
        pyramid = self.fpn(features)
        fused = None
        for level, blocks in enumerate(self.branches):
            x = pyramid[level]
            for step, block in enumerate(blocks):
                x = block(x)
                if level:
                    x = resize_bilinear(x, pyramid[level - step - 1].shape[-2:])
            fused = x if fused is None else fused + x
        return self.classifier(fused)


class ResNet50SemanticFPN(ResNet18FPN):
    """Reuse the existing backbone/head training policy and native-size forward API."""
    def __init__(self, mode):
        nn.Module.__init__(self)
        self.mode = mode
        base = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
        # Detectron2's default MSRA ResNet uses the stride in conv1 of each bottleneck.
        for stage in (base.layer2, base.layer3, base.layer4):
            stage[0].conv1.stride = (2, 2)
            stage[0].conv2.stride = (1, 1)
        self.backbone = nn.Sequential(OrderedDict(
            (name, getattr(base, name)) for name in
            ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")))
        self.head = SemanticHead()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(mode == "full_finetune")


def destination_key(source):
    if source.startswith("backbone.bottom_up.stem.conv1."):
        suffix = source.removeprefix("backbone.bottom_up.stem.conv1.")
        return "backbone.bn1." + suffix[5:] if suffix.startswith("norm.") else "backbone.conv1." + suffix
    match = re.fullmatch(r"backbone\.bottom_up\.res([2-5])\.(\d+)\.(conv[123]|shortcut)\.(.+)", source)
    if match:
        stage, block, layer, suffix = match.groups()
        prefix = f"backbone.layer{int(stage) - 1}.{block}."
        if layer == "shortcut":
            return prefix + ("downsample.1." + suffix[5:] if suffix.startswith("norm.") else "downsample.0." + suffix)
        return prefix + ("bn" + layer[-1] + "." + suffix[5:] if suffix.startswith("norm.") else layer + "." + suffix)
    match = re.fullmatch(r"backbone\.fpn_(lateral|output)([2-5])\.(.+)", source)
    if match:
        kind, level, suffix = match.groups()
        return f"head.fpn.{'lateral' if kind == 'lateral' else 'smooth'}.{int(level) - 2}.{suffix}"
    match = re.fullmatch(r"sem_seg_head\.p([2-5])\.(\d+)\.(.+)", source)
    if match:
        level, operation, suffix = match.groups()
        # In the official Sequential, upsample ops occupy odd positions (no weights).
        block = int(operation) // 2
        return f"head.branches.{int(level) - 2}.{block}." + (
            suffix if suffix.startswith("norm.") else "conv." + suffix)
    if source.startswith("sem_seg_head.predictor.") or source.startswith(("proposal_generator.", "roi_heads.")):
        return None
    raise ValueError(f"Unrecognized official checkpoint tensor: {source}")


def load_coco(model, path=MODEL_PATH):
    # This is the verified checkpoint downloaded from the official Meta model zoo.
    with path.open("rb") as stream:
        payload = pickle.load(stream, encoding="latin1")
    state = model.state_dict()
    converted, omitted = {}, []
    for source, value in payload["model"].items():
        key = destination_key(source)
        if key is None:
            omitted.append(source)
            continue
        tensor = torch.from_numpy(value.copy()) if isinstance(value, np.ndarray) else value.detach().cpu()
        if key not in state or state[key].shape != tensor.shape:
            raise ValueError(f"Checkpoint tensor mismatch: {source} -> {key}")
        if key in converted:
            raise ValueError(f"Duplicate converted tensor: {key}")
        converted[key] = tensor
    expected = set(state) - {"head.classifier.weight", "head.classifier.bias"}
    if set(converted) != expected:
        raise ValueError(f"Incomplete pretrained transfer: missing={sorted(expected - set(converted))}")
    state.update(converted)
    model.load_state_dict(state, strict=True)
    return dict(loaded_tensors=len(converted), omitted_tensors=len(omitted),
                reinitialized=["head.classifier.weight", "head.classifier.bias"])


def build_model(*, mode, seed, weights_path=None):
    if mode not in ("head_only", "full_finetune"):
        raise ValueError(f"Unknown mode: {mode}")
    if weights_path is not None:
        if Path(weights_path).resolve() != MODEL_PATH.resolve():
            raise ValueError("Only the verified official COCO checkpoint is supported for initialization")
        verify_assets()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ResNet50SemanticFPN(mode)
        if weights_path is not None:
            model.pretrained_transfer = load_coco(model)
    model.train()
    return model
