"""Original native geometry, batching and split validation in the organized layout."""
import hashlib
import json
import math
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from .paths import ROOT, DATA, SPLITS
from fpn_experiment.data import remap_mask
from fpn_experiment.io import json_read, json_write, sha256
from fpn_experiment.randomness import sample_seed, epoch_order
from fpn_experiment.transforms import MEAN, STD
BASE = ROOT / "provenance"
VOC = DATA / "VOC2012"
def _dataset_digest(splits, rows):
    by_id = {r["image_id"]: r for r in rows}
    hashes = hashlib.sha256()
    for image_id in sorted(set(sum(splits.values(), []))):
        row = by_id[image_id]
        hashes.update(json.dumps([image_id, row["image_sha256"], row["mask_sha256"]]).encode())
    return hashes.hexdigest()


def verify_prepared():
    destination = SPLITS
    manifest = json_read(destination / "prepared.json")
    splits = {n: (destination / f"{n}.txt").read_text().split() for n in ("train","val","test")}
    rows = json_read(destination / "source_index.json")
    if sha256(destination / "source_index.json") != manifest["source_index_sha256"]:
        raise ValueError("Source index changed")
    for name in splits:
        if sha256(destination / f"{name}.txt") != manifest["split_hashes"][name]:
            raise ValueError("Expanded split changed")
        if sha256(BASE / "baseline_splits" / f"{name}.txt") != manifest["old_split_hashes"][name]:
            raise ValueError("Baseline split changed")
    if splits["val"] != (BASE/"baseline_splits/val.txt").read_text().split() or splits["test"] != (BASE/"baseline_splits/test.txt").read_text().split():
        raise ValueError("Internal evaluation IDs changed")
    if set(splits["train"]) & set(splits["val"] + splits["test"]):
        raise ValueError("Training/heldout overlap")
    by_id = {r["image_id"]:r for r in rows}
    heldout_hashes = {by_id[i]["image_sha256"] for i in splits["val"] + splits["test"]}
    if any(by_id[i]["image_sha256"] in heldout_hashes for i in splits["train"]):
        raise ValueError("Photo-content overlap with heldout set")
    for image_id in set(sum(splits.values(), [])):
        row = by_id[image_id]
        if sha256(VOC/"JPEGImages"/f"{image_id}.jpg") != row["image_sha256"] or sha256(VOC/"SegmentationClass"/f"{image_id}.png") != row["mask_sha256"]:
            raise ValueError(f"Original data changed: {image_id}")
    if _dataset_digest(splits, rows) != manifest["selected_data_sha256"]:
        raise ValueError("Selected dataset identity differs from the original split")
    return splits, rows, manifest


class NativeDataset(Dataset):
    def __init__(self, ids, *, training=False, seed=42, epoch=0):
        self.ids, self.training, self.seed, self.epoch = list(ids), training, seed, epoch

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        with Image.open(VOC/"JPEGImages"/f"{image_id}.jpg") as source:
            array = np.array(source.convert("RGB"), dtype=np.float32)/255
        with Image.open(VOC/"SegmentationClass"/f"{image_id}.png") as source:
            mask = remap_mask(np.array(source))
        x = torch.from_numpy(array).permute(2,0,1)
        y = torch.from_numpy(mask.astype(np.int64))
        if self.training and random.Random(sample_seed(seed=self.seed, epoch=self.epoch,
                                                       image_id=image_id)).random() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        return dict(image=((x-MEAN)/STD).contiguous(), target=y.contiguous(), image_id=image_id)


def collate_native(items):
    max_h = math.ceil(max(r["image"].shape[-2] for r in items)/32)*32
    max_w = math.ceil(max(r["image"].shape[-1] for r in items)/32)*32
    images = torch.zeros(len(items),3,max_h,max_w,dtype=torch.float32)
    targets = torch.full((len(items),max_h,max_w),255,dtype=torch.long)
    sizes = []
    for i, item in enumerate(items):
        h,w = item["target"].shape
        images[i,:,:h,:w], targets[i,:h,:w] = item["image"], item["target"]
        sizes.append((h,w))
    return dict(images=images, targets=targets, native_targets=[r["target"] for r in items],
                sizes=sizes, image_ids=[r["image_id"] for r in items], fallbacks=0)


def native_batches(ids, rows, *, seed=42, epoch=0, training=False):
    by_id = {r["image_id"]:r for r in rows}
    order = epoch_order(ids, seed=seed, epoch=epoch) if training else list(ids)
    buckets = {0:[],1:[],2:[]}
    for image_id in order:
        r = by_id[image_id]
        ratio = r["width"]/r["height"]
        buckets[0 if ratio<0.9 else 2 if ratio>1.1 else 1].append(image_id)
    batches, remainder = [], []
    for bucket in buckets.values():
        full = len(bucket)//8*8
        batches.extend(bucket[i:i+8] for i in range(0,full,8))
        remainder.extend(bucket[full:])
    full = len(remainder)//8*8
    batches.extend(remainder[i:i+8] for i in range(0,full,8))
    if training:
        random.Random(sample_seed(seed=seed,epoch=epoch,image_id="__native_batches__")).shuffle(batches)
    if remainder[full:]:
        batches.append(remainder[full:])
    index = {image_id:i for i,image_id in enumerate(ids)}
    return [[index[image_id] for image_id in batch] for batch in batches]


def loader(ids, rows, generator, *, training=False, seed=42, epoch=0):
    return DataLoader(NativeDataset(ids,training=training,seed=seed,epoch=epoch),
                      batch_sampler=native_batches(ids,rows,training=training,seed=seed,epoch=epoch),
                      num_workers=0,collate_fn=collate_native,generator=generator)
