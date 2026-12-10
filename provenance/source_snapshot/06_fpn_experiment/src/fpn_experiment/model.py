from collections import OrderedDict
from pathlib import Path
import torch
from torch import nn
from torchvision.models import resnet18
from .numerics import resize_bilinear


class FPNHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, 128, 1) for c in (64, 128, 256, 512))
        self.smooth = nn.ModuleList(nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True)) for _ in range(3))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Conv2d(128, 7, 1)

    def forward(self, features):
        lateral = [layer(x) for layer, x in zip(self.lateral, features)]
        top = lateral[3]
        for level in (2, 1, 0):
            top = self.smooth[level](lateral[level] + resize_bilinear(top, lateral[level].shape[-2:]))
        return self.classifier(self.dropout(top))


class ResNet18FPN(nn.Module):
    def __init__(self, base, mode):
        super().__init__()
        self.mode = mode
        self.backbone = nn.Sequential(OrderedDict(
            (name, getattr(base, name)) for name in
            ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")))
        self.head = FPNHead()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(mode == "full_finetune")

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "head_only":
            self.backbone.eval()
        return self

    def extract_features(self, x):
        features = []
        for name, layer in self.backbone.named_children():
            x = layer(x)
            if name.startswith("layer"):
                features.append(x)
        return tuple(features)

    def forward(self, x):
        return resize_bilinear(self.head(self.extract_features(x)), x.shape[-2:])


def build_model(*, mode, seed, weights_path):
    if mode not in ("head_only", "full_finetune"):
        raise ValueError(f"Unknown mode: {mode}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base = resnet18(weights=None)  # Never download weights implicitly.
        if weights_path is not None:
            state = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
            base.load_state_dict(state, strict=True)
        model = ResNet18FPN(base, mode)
    model.train()
    return model
