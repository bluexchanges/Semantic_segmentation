"""Only RGB photometric augmentation changes; native geometry/masks stay fixed."""
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "07_fpn_expanded"
# Dependency modules must not shadow this experiment's run.py/report.py.
if str(PARENT) not in sys.path:
    sys.path.append(str(PARENT))
sys.path.insert(0, str(ROOT.parent / "06_fpn_experiment" / "src"))

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import DataLoader
import expanded_data as native
from fpn_experiment.data import remap_mask
from fpn_experiment.randomness import sample_seed
from fpn_experiment.transforms import MEAN, STD

VOC = native.VOC
COLOR_JITTER = dict(probability=0.5, brightness=0.15, contrast=0.15,
                    saturation=0.10, hue=0.0)


def sample_color_parameters(*, seed, epoch, image_id):
    rng = random.Random(sample_seed(seed=seed, epoch=epoch, image_id=image_id + ":color_jitter"))
    applied = rng.random() < COLOR_JITTER["probability"]
    factors = {name: rng.uniform(1 - COLOR_JITTER[name], 1 + COLOR_JITTER[name])
               for name in ("brightness", "contrast", "saturation")}
    order = list(factors)
    rng.shuffle(order)
    return dict(applied=applied, factors=factors, order=order)


def apply_color_jitter(image, parameters):
    if not parameters["applied"]:
        return image
    enhancers = dict(brightness=ImageEnhance.Brightness, contrast=ImageEnhance.Contrast,
                     saturation=ImageEnhance.Color)
    for name in parameters["order"]:
        image = enhancers[name](image).enhance(parameters["factors"][name])
    return image


class ColorDataset(native.NativeDataset):
    def __getitem__(self, index):
        image_id = self.ids[index]
        with Image.open(VOC / "JPEGImages" / f"{image_id}.jpg") as source:
            image = source.convert("RGB")
        with Image.open(VOC / "SegmentationClass" / f"{image_id}.png") as source:
            mask = remap_mask(np.array(source))
        if image.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"Image/mask shape mismatch: {image_id}")
        if self.training:
            image = apply_color_jitter(image, sample_color_parameters(
                seed=self.seed, epoch=self.epoch, image_id=image_id))
        array = np.array(image, dtype=np.float32) / 255
        x = torch.from_numpy(array).permute(2, 0, 1)
        y = torch.from_numpy(mask.astype(np.int64))
        # Same flip seed/decision as experiment 07, independent of color RNG.
        if self.training and random.Random(sample_seed(seed=self.seed, epoch=self.epoch,
                                                       image_id=image_id)).random() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        return dict(image=((x - MEAN) / STD).contiguous(), target=y.contiguous(),
                    image_id=image_id)


def loader(ids, rows, generator, *, training=False, seed=42, epoch=0):
    return DataLoader(ColorDataset(ids, training=training, seed=seed, epoch=epoch),
                      batch_sampler=native.native_batches(
                          ids, rows, training=training, seed=seed, epoch=epoch),
                      num_workers=0, collate_fn=native.collate_native, generator=generator)
