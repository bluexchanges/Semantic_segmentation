import math
import random
import numpy as np
from PIL import Image
import torch
from .randomness import sample_seed

MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]


def _image_tensor(image):
    return torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)


def _target_tensor(mask):
    return torch.from_numpy(np.array(mask, dtype=np.int64))


def sample_train_parameters(*, seed, epoch, image_id, attempt=0):
    rng = random.Random(sample_seed(seed=seed, epoch=epoch,
                                   image_id=f"{image_id}:attempt:{attempt}"))
    scale = rng.uniform(0.75, 1.25)
    edge = math.floor(320 * scale + 0.5)
    return dict(scale=scale, top=rng.randint(0, max(0, edge - 320)),
                left=rng.randint(0, max(0, edge - 320)), flip=rng.random() < 0.5)


def apply_train_transform(image, mask, parameters):
    edge = math.floor(320 * parameters["scale"] + 0.5)
    if not 240 <= edge <= 400:
        raise ValueError("Scale outside baseline range")
    image = image.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR)
    mask = mask.resize((320, 320), Image.Resampling.NEAREST)
    image = image.resize((edge, edge), Image.Resampling.BILINEAR)
    mask = mask.resize((edge, edge), Image.Resampling.NEAREST)
    x, y = _image_tensor(image), _target_tensor(mask)
    if edge < 320:
        padded_x = MEAN.expand(3, 320, 320).clone()
        padded_y = torch.full((320, 320), 255, dtype=torch.long)
        padded_x[:, :edge, :edge], padded_y[:edge, :edge] = x, y
        x, y = padded_x, padded_y
    top, left = parameters["top"], parameters["left"]
    if not (0 <= top <= max(0, edge - 320) and 0 <= left <= max(0, edge - 320)):
        raise ValueError("Crop coordinates outside image")
    x, y = x[:, top:top + 320, left:left + 320], y[top:top + 320, left:left + 320]
    if parameters["flip"]:
        x, y = x.flip(-1), y.flip(-1)
    return dict(image=((x - MEAN) / STD).contiguous(), target=y.contiguous())


def train_transform(image, mask, *, seed, epoch, image_id):
    for attempt in range(11):
        params = sample_train_parameters(seed=seed, epoch=epoch, image_id=image_id, attempt=attempt)
        result = apply_train_transform(image, mask, params)
        if (result["target"] != 255).any().item():
            return {**result, "used_fallback": False}
    result = apply_train_transform(image, mask, dict(scale=1, top=0, left=0, flip=False))
    if not (result["target"] != 255).any().item():
        raise ValueError(f"Image {image_id} contains no valid pixels even before augmentation")
    return {**result, "used_fallback": True}


def eval_transform(image, mask, *, image_id):
    image = image.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR)
    target = _target_tensor(mask)
    return dict(image=(_image_tensor(image) - MEAN) / STD, target=target,
                original_size=tuple(target.shape), image_id=image_id)
