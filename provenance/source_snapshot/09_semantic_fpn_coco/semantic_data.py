"""Reuse the frozen 700/30/30 split and jitter; adapt normalization to MSRA COCO weights."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "08_fpn_colorjitter"
NATIVE_ROOT = ROOT.parent / "07_fpn_expanded"
sys.path.insert(0, str(ROOT.parent / "06_fpn_experiment/src"))
for path in (PARENT, NATIVE_ROOT):
    if str(path) not in sys.path:
        sys.path.append(str(path))

import torch
from torch.utils.data import DataLoader
import color_data as color
from fpn_experiment.transforms import MEAN, STD

native = color.native
VOC = native.VOC
PIXEL_MEAN = [103.530, 116.280, 123.675]


class CocoDataset(color.ColorDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        # ColorDataset has already applied the exact same RGB jitter/paired flip.
        # Undo only its ImageNet normalization, before the native batch is padded.
        rgb = item["image"] * STD + MEAN
        item["image"] = (rgb.flip(0) * 255 - torch.tensor(PIXEL_MEAN)[:, None, None]).contiguous()
        return item


def loader(ids, rows, generator, *, training=False, seed=42, epoch=0):
    return DataLoader(CocoDataset(ids, training=training, seed=seed, epoch=epoch),
                      batch_sampler=native.native_batches(ids, rows, training=training,
                                                          seed=seed, epoch=epoch),
                      num_workers=0, collate_fn=native.collate_native, generator=generator)
