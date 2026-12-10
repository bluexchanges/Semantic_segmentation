"""Configure an isolated instance of the unchanged 07 training engine."""
import hashlib
import importlib.util
from pathlib import Path

from color_data import ROOT, PARENT, COLOR_JITTER, loader
import expanded_data as native
import expanded_train as reference
from fpn_experiment.io import json_read

_ENGINE = None


def protocol_hashes():
    hashes = native.protocol_hashes()
    lock = json_read(PARENT / "experiment.lock.json")["source_hashes"]
    for name in ("base_code", "expanded_code", "pretrained"):
        if hashes[name] != lock[name]:
            raise ValueError(f"Frozen parent source changed: {name}")
    hashes["color_code"] = hashlib.sha256(b"".join(
        path.name.encode() + path.read_bytes() for path in sorted(ROOT.glob("*.py")))).hexdigest()
    return hashes


def make_config(mode, manifest):
    cfg = reference.make_config(mode, manifest)
    cfg.update(protocol="native_colorjitter_v1",
               augmentation="horizontal flip 0.5 + RGB ColorJitter probability 0.5; no resize/scale/crop",
               color_jitter=dict(COLOR_JITTER))
    return cfg


def engine():
    global _ENGINE
    if _ENGINE is None:
        protocol_hashes()
        # Load a separate module object: injected globals do not alter either
        # expanded_train or expanded_data in the frozen 07 experiment.
        spec = importlib.util.spec_from_file_location(
            "_colorjitter_training_engine", PARENT / "expanded_train.py")
        instance = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(instance)
        instance.ROOT = ROOT
        instance.loader = loader
        instance.make_config = make_config
        instance.protocol_hashes = protocol_hashes
        _ENGINE = instance
    return _ENGINE


def preflight_is_current():
    path = ROOT / "checks/preflight.json"
    if not path.exists():
        return False
    report = json_read(path)
    return report.get("status") == "passed" and report.get("source_hashes") == protocol_hashes()
