"""Download the explicitly requested official COCO Panoptic FPN checkpoint."""
import hashlib
import json
from pathlib import Path
import urllib.request

from .paths import ROOT
ASSETS = ROOT / "models/pretrained"
CHECKPOINT_URL = ("https://dl.fbaipublicfiles.com/detectron2/COCO-PanopticSegmentation/"
                  "panoptic_fpn_R_50_3x/139514569/model_final_c10459.pkl")
MODEL_PATH = ASSETS / "model_final_c10459.pkl"
MD5_PREFIX = "c10459"
SOURCE_FILES = (
    "MODEL_ZOO.md", "LICENSE",
    "configs/COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml",
    "configs/COCO-PanopticSegmentation/Base-Panoptic-FPN.yaml",
    "configs/Base-RCNN-FPN.yaml",
    "detectron2/config/defaults.py",
    "detectron2/modeling/meta_arch/semantic_seg.py",
    "detectron2/modeling/backbone/fpn.py",
    "detectron2/modeling/backbone/resnet.py",
)


def digest(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "SemanticFPN-research"})
    with urllib.request.urlopen(request, timeout=120) as response, temp.open("wb") as output:
        size = 0
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            output.write(chunk)
            size += len(chunk)
    if size == 0:
        raise ValueError(f"Empty download: {url}")
    temp.replace(destination)
    print(f"Downloaded {destination.name}: {size / 1024**2:.1f} MiB", flush=True)


def verify_assets():
    path = ASSETS / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("Official weights missing; run download_assets.py first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["checkpoint"]["url"] != CHECKPOINT_URL:
        raise ValueError("Unexpected checkpoint provenance")
    for item in [manifest["checkpoint"], *manifest["official_sources"]]:
        path = ASSETS / item["path"]
        if not path.is_file() or digest(path) != item["sha256"]:
            raise ValueError(f"Downloaded asset changed or missing: {path}")
    if not digest(MODEL_PATH, "md5").startswith(MD5_PREFIX):
        raise ValueError("Official checkpoint MD5 prefix mismatch")
    return manifest


def main():
    if (ASSETS / "manifest.json").exists():
        verify_assets()
        print("Official assets already downloaded and verified.")
        return
    ASSETS.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        download(CHECKPOINT_URL, MODEL_PATH)
    md5 = digest(MODEL_PATH, "md5")
    if not md5.startswith(MD5_PREFIX):
        raise ValueError("Checkpoint does not match the published MD5 filename prefix")
    api = "https://api.github.com/repos/facebookresearch/detectron2/commits/main"
    request = urllib.request.Request(api, headers={"User-Agent": "SemanticFPN-research"})
    with urllib.request.urlopen(request, timeout=60) as response:
        commit = json.load(response)["sha"]
    sources = []
    for relative in SOURCE_FILES:
        url = f"https://raw.githubusercontent.com/facebookresearch/detectron2/{commit}/{relative}"
        dest = ASSETS / "official_source" / relative
        download(url, dest)
        sources.append(dict(path=str(dest.relative_to(ASSETS)).replace("\\", "/"),
                            url=url, sha256=digest(dest)))
    manifest = dict(model="Detectron2 COCO Panoptic FPN R50 3x",
                    paper="https://arxiv.org/abs/1901.02446",
                    model_zoo="https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md",
                    license="CC-BY-SA-3.0 (weights); Apache-2.0 (code)",
                    source_commit=commit,
                    checkpoint=dict(path=MODEL_PATH.name, url=CHECKPOINT_URL,
                                    sha256=digest(MODEL_PATH), md5=md5,
                                    published_md5_prefix=MD5_PREFIX, bytes=MODEL_PATH.stat().st_size),
                    official_sources=sources)
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_assets()
    print("Official checkpoint/config/source snapshot verified; no training started.", flush=True)


if __name__ == "__main__":
    main()
