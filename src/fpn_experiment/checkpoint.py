"""Only load checkpoints produced by this experiment (trusted local files)."""
import copy
import os
from pathlib import Path
import random
import numpy as np
import torch


def _rng_state():
    state = dict(python=random.getstate(), numpy=np.random.get_state(),
                 torch=torch.get_rng_state())
    if torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def save_checkpoint(path, *, model, optimizer, scheduler, stopper, epoch,
                    config, source_hashes, data_generator, history=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), stopper=stopper.state_dict(),
                   epoch=int(epoch), config=copy.deepcopy(config),
                   source_hashes=copy.deepcopy(source_hashes), rng=_rng_state(),
                   data_generator=data_generator.get_state())
    if history is not None:
        payload["history"] = copy.deepcopy(history)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_checkpoint(path):
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def load_checkpoint(path, *, model, optimizer, scheduler, stopper,
                    expected_config, expected_source_hashes, data_generator):
    payload = read_checkpoint(path)
    if payload["config"] != expected_config:
        raise ValueError("Resume configuration differs from checkpoint")
    if payload["source_hashes"] != expected_source_hashes:
        raise ValueError("Resume source/split/pretrained hashes differ")
    state = payload["stopper"]
    current = stopper.state_dict()
    if (state["patience"], state["min_delta"]) != (current["patience"], current["min_delta"]):
        raise ValueError("Resume early-stopping configuration differs")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    stopper.load_state_dict(payload["stopper"])
    data_generator.set_state(payload["data_generator"])
    rng = payload["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if "cuda" in rng:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(payload["epoch"])
