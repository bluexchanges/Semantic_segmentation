"""Isolated training engine; the frozen 06/07/08 source trees are never modified."""
import hashlib
import importlib.util

from semantic_data import ROOT, PARENT, NATIVE_ROOT, loader
from download_assets import ASSETS, MODEL_PATH, verify_assets
from semantic_model import build_model
import experiment as color_experiment
from fpn_experiment.io import json_read, sha256

_ENGINE = None
ARCHITECTURE = dict(name="Semantic FPN", backbone="ResNet50 MSRA stride-in-1x1",
                    fpn_channels=256, semantic_channels=128, group_norm_groups=32,
                    semantic_branch_blocks=[1, 1, 2, 3], common_stride=4,
                    fpn_upsample="nearest", semantic_upsample="bilinear align_corners=False",
                    backbone_normalization="FrozenBatchNorm2d in both modes",
                    initialization="official COCO Panoptic FPN R50 3x; new 7-class classifier",
                    paper="https://arxiv.org/abs/1901.02446")


def protocol_hashes():
    hashes = color_experiment.protocol_hashes()
    lock = json_read(PARENT / "experiment.lock.json")["source_hashes"]
    if any(lock.get(key) != value for key, value in hashes.items()):
        raise ValueError("Frozen experiment 08 source/pretrained hashes changed")
    verify_assets()
    hashes["baseline_pretrained"] = hashes["pretrained"]
    hashes["pretrained"] = sha256(MODEL_PATH)
    hashes.update(official_assets=sha256(ASSETS / "manifest.json"),
                  semantic_code=hashlib.sha256(b"".join(
                      p.name.encode() + p.read_bytes() for p in sorted(ROOT.glob("*.py")))).hexdigest())
    return hashes


def make_config(mode, manifest):
    cfg = color_experiment.make_config(mode, manifest)
    cfg.update(protocol="semantic_fpn_r50_coco_v1", head_type="semantic_fpn", architecture=dict(ARCHITECTURE),
               pretrained_weights="Detectron2 COCO Panoptic FPN R50 3x",
               normalization=dict(format="BGR", scale=255, mean=[103.530, 116.280, 123.675], std=[1, 1, 1]))
    return cfg


def engine():
    global _ENGINE
    if _ENGINE is None:
        protocol_hashes()
        spec = importlib.util.spec_from_file_location("_semantic_fpn_engine", NATIVE_ROOT / "expanded_train.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.ROOT, module.WEIGHTS = ROOT, MODEL_PATH
        module.loader, module.build_model = loader, build_model
        module.make_config, module.protocol_hashes = make_config, protocol_hashes
        _ENGINE = module
    return _ENGINE


def preflight_is_current():
    path = ROOT / "checks/preflight.json"
    if not path.exists():
        return False
    report = json_read(path)
    return report.get("status") == "passed" and report.get("source_hashes") == protocol_hashes()
