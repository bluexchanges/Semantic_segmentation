"""Expanded real-photo dataset with native geometry and fixed old holdouts."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BASE = REPO / "06_fpn_experiment"
sys.path.insert(0, str(BASE / "src"))

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from fpn_experiment.data import remap_mask
from fpn_experiment.io import json_read, json_write, sha256, VOC, WEIGHTS
from fpn_experiment.randomness import sample_seed, epoch_order
from fpn_experiment.transforms import MEAN, STD

CLASSES = (5, 9, 11, 16, 18, 20)


def protocol_hashes():
    package = BASE / "src/fpn_experiment"
    return dict(
        base_code=hashlib.sha256(b"".join(p.name.encode() + p.read_bytes()
                                        for p in sorted(package.glob("*.py")))).hexdigest(),
        expanded_code=hashlib.sha256(b"".join(p.name.encode() + p.read_bytes()
                                            for p in sorted(ROOT.glob("*.py")))).hexdigest(),
        pretrained=sha256(WEIGHTS))


def split_stats(ids, rows):
    by_id = {r["image_id"]: r for r in rows}
    images, pixels, void = [0]*7, [0]*7, 0
    for image_id in ids:
        row = by_id[image_id]
        for i, count in enumerate(row["pixels"]):
            images[i] += count > 0
            pixels[i] += count
        void += row["void_pixels"]
    return dict(size=len(ids), image_counts=images, pixel_counts=pixels, void_pixels=void)


def _dataset_digest(splits, rows):
    by_id = {r["image_id"]: r for r in rows}
    hashes = hashlib.sha256()
    for image_id in sorted(set(sum(splits.values(), []))):
        row = by_id[image_id]
        hashes.update(json.dumps([image_id, row["image_sha256"], row["mask_sha256"]]).encode())
    return hashes.hexdigest()


def prepare(train_count=700):
    from tqdm import tqdm
    destination = ROOT / "splits"
    manifest_path = destination / "prepared.json"
    if manifest_path.exists():
        manifest = json_read(manifest_path)
        if manifest["requested_train_count"] != train_count:
            raise ValueError("Existing expanded experiment has another training budget")
        verify_prepared()
        print("Expanded split already prepared and verified.", flush=True)
        return manifest
    original = {n: (BASE / "splits" / f"{n}.txt").read_text().split()
                for n in ("train", "val", "test")}
    if set(original["val"]) & set(original["test"]):
        raise ValueError("Old evaluation split overlap")
    heldout = set(original["val"] + original["test"])
    official = {n: set((VOC / "ImageSets/Segmentation" / f"{n}.txt").read_text().split())
                for n in ("train", "val")}
    ids = sorted(official["train"] | official["val"])
    rows = []
    for image_id in tqdm(ids, desc="Index real VOC train+val", unit="image"):
        mask_path = VOC / "SegmentationClass" / f"{image_id}.png"
        image_path = VOC / "JPEGImages" / f"{image_id}.jpg"
        with Image.open(mask_path) as source:
            raw = np.array(source)
        if raw.ndim != 2 or not set(np.unique(raw).tolist()) <= set(range(21)) | {255}:
            raise ValueError(f"Invalid indexed VOC mask: {image_id}")
        mapped = remap_mask(raw)
        if not any(np.any(mapped == c) for c in range(1,7)):
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        if (height, width) != raw.shape:
            raise ValueError(f"Image/mask shape mismatch: {image_id}")
        rows.append(dict(image_id=image_id, width=width, height=height,
                         source="VOC_official_train" if image_id in official["train"] else "VOC_official_val",
                         pixels=[int(np.sum(mapped == c)) for c in range(7)],
                         void_pixels=int(np.sum(mapped == 255)),
                         image_sha256=sha256(image_path), mask_sha256=sha256(mask_path)))
    by_id = {r["image_id"]: r for r in rows}
    if not heldout <= set(by_id):
        raise ValueError("A fixed heldout image is no longer eligible")
    heldout_hashes = {by_id[i]["image_sha256"] for i in heldout}
    candidates = [r["image_id"] for r in rows
                  if r["image_id"] not in heldout and r["image_sha256"] not in heldout_hashes]
    # One real photograph per training ID/content hash, not augmented copies.
    unique, seen_hashes = [], set()
    for image_id in sorted(candidates, key=lambda i: (i not in original["train"], i)):
        digest = by_id[image_id]["image_sha256"]
        if digest not in seen_hashes:
            unique.append(image_id)
            seen_hashes.add(digest)
    old_train = sorted(set(original["train"]) & set(unique))
    extra = sorted(set(unique) - set(old_train))
    random.Random(42).shuffle(extra)
    count = min(train_count, len(unique))
    if count < len(old_train):
        raise ValueError("Training budget is smaller than the preserved baseline train set")
    if count < train_count:
        print(f"Only {count} eligible unique real photos available; using all of them.", flush=True)
    selected = sorted(old_train + extra[:count - len(old_train)])
    splits = dict(train=selected, val=original["val"], test=original["test"])
    if (set(selected) & heldout or len(set(selected)) != count or count < 200):
        raise ValueError("Expanded training split invalid")
    stats = {n: split_stats(value, rows) for n, value in splits.items()}
    if any(v < 20 for v in stats["train"]["image_counts"][1:]):
        raise ValueError("Expanded training class quota violated")
    destination.mkdir(parents=True, exist_ok=True)
    for name, values in splits.items():
        (destination / f"{name}.txt").write_text("\n".join(values) + "\n", encoding="utf-8")
    json_write(destination / "source_index.json", rows)
    manifest = dict(
        requested_train_count=train_count, actual_train_count=count,
        eligible_real_trainval=len(rows), available_after_holdout=len(unique),
        duplicates_or_holdout_content_excluded=len(candidates)-len(unique),
        kept_old_train=len(old_train), split_seed=42, stats=stats,
        source_policy="VOC2012 official train+val, excluding fixed INTERNAL val/test IDs and exact photo duplicates",
        evaluation_policy="Internal evaluation only; official VOC val has been used in training",
        old_split_hashes={n: sha256(BASE / "splits" / f"{n}.txt") for n in splits},
        split_hashes={n: sha256(destination / f"{n}.txt") for n in splits},
        source_index_sha256=sha256(destination / "source_index.json"),
        selected_data_sha256=_dataset_digest(splits, rows))
    json_write(manifest_path, manifest)
    for name, value in stats.items():
        print(f"{name}: {value['size']} real images; class image counts={value['image_counts']}", flush=True)
    print(f"Sources: {sum(by_id[i]['source']=='VOC_official_train' for i in selected)} official train + "
          f"{sum(by_id[i]['source']=='VOC_official_val' for i in selected)} official val", flush=True)
    return manifest


def verify_prepared():
    destination = ROOT / "splits"
    manifest = json_read(destination / "prepared.json")
    splits = {n: (destination / f"{n}.txt").read_text().split() for n in ("train","val","test")}
    rows = json_read(destination / "source_index.json")
    if sha256(destination / "source_index.json") != manifest["source_index_sha256"]:
        raise ValueError("Source index changed")
    for name in splits:
        if sha256(destination / f"{name}.txt") != manifest["split_hashes"][name]:
            raise ValueError("Expanded split changed")
        if sha256(BASE / "splits" / f"{name}.txt") != manifest["old_split_hashes"][name]:
            raise ValueError("Baseline split changed")
    if splits["val"] != (BASE/"splits/val.txt").read_text().split() or splits["test"] != (BASE/"splits/test.txt").read_text().split():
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
