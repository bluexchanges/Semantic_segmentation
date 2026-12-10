"""Data randomness does not consume Python/NumPy/PyTorch global generators."""
import hashlib
import json
import random


def sample_seed(*, seed, epoch, image_id):
    raw = json.dumps([int(seed), int(epoch), str(image_id)], ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def epoch_order(image_ids, *, seed, epoch):
    result = list(image_ids)
    random.Random(sample_seed(seed=seed, epoch=epoch, image_id="__order__")).shuffle(result)
    return result
