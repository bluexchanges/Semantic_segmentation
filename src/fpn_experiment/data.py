from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .transforms import train_transform, eval_transform

VOC_CLASSES = (5, 9, 11, 16, 18, 20)


def remap_mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or np.any(mask < 0) or np.any(mask > 255):
        raise ValueError("Mask must be an indexed 2D image")
    lut = np.zeros(256, dtype=np.uint8)
    for new_id, old_id in enumerate(VOC_CLASSES, 1):
        lut[old_id] = new_id
    lut[255] = 255
    return lut[mask]


def collate_eval(items):
    return dict(images=torch.stack([r["image"] for r in items]),
                targets=[r["target"] for r in items],
                image_ids=[r["image_id"] for r in items])


def collate_train(items):
    return dict(images=torch.stack([r["image"] for r in items]),
                targets=torch.stack([r["target"] for r in items]),
                image_ids=[r["image_id"] for r in items],
                fallbacks=sum(r["used_fallback"] for r in items))


class VOCDataset(Dataset):
    def __init__(self, voc_root, image_ids, *, training=False, seed=42, epoch=0):
        self.root, self.ids = Path(voc_root), list(image_ids)
        self.training, self.seed, self.epoch = training, seed, epoch

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        with Image.open(self.root / "JPEGImages" / f"{image_id}.jpg") as source:
            image = source.convert("RGB")
        with Image.open(self.root / "SegmentationClass" / f"{image_id}.png") as source:
            mask = Image.fromarray(remap_mask(np.array(source)))
        if image.size != mask.size:
            raise ValueError(f"Image/mask dimension mismatch: {image_id}")
        if self.training:
            result = train_transform(image, mask, seed=self.seed, epoch=self.epoch,
                                     image_id=image_id)
            return {**result, "image_id": image_id}
        return eval_transform(image, mask, image_id=image_id)


def read_voc_records(voc_root, *, progress=False):
    root = Path(voc_root)
    ids = (root / "ImageSets/Segmentation/train.txt").read_text().split()
    if len(set(ids)) != len(ids):
        raise ValueError("Official train contains duplicate IDs")
    iterator = ids
    if progress:
        from tqdm import tqdm
        iterator = tqdm(ids, desc="Scan original VOC train", unit="image")
    records = []
    for image_id in iterator:
        with Image.open(root / "JPEGImages" / f"{image_id}.jpg") as image:
            size = image.size
            image.verify()
        with Image.open(root / "SegmentationClass" / f"{image_id}.png") as mask:
            if mask.size != size:
                raise ValueError(f"Image/mask dimension mismatch: {image_id}")
            array = np.array(mask)
            if array.ndim != 2:
                raise ValueError(f"Expected indexed 2D VOC mask: {image_id}")
            values, counts = np.unique(array, return_counts=True)
        pixels = dict(zip(map(int, values), map(int, counts)))
        if not set(pixels) <= set(range(21)) | {255}:
            raise ValueError(f"Invalid VOC class values: {image_id}")
        records.append(dict(image_id=image_id, pixel_counts=pixels))
    return records
