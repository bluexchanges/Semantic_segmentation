import hashlib
import json
import os
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[2]
REPO = EXPERIMENT.parent
VOC = REPO / "01_raw_data/VOCdevkit/VOC2012"
WEIGHTS = REPO / "03_pretrained_weights/checkpoints/resnet18-f37072fd.pth"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    os.replace(temp, path)


def source_hashes(split_dir, weights):
    split_dir = Path(split_dir)
    result = {name: sha256(split_dir / f"{name}.txt") for name in ("train", "val", "test")}
    result["pretrained"] = sha256(weights)
    package = Path(__file__).parent
    result["code"] = hashlib.sha256(b"".join(
        p.name.encode() + p.read_bytes() for p in sorted(package.glob("*.py")))).hexdigest()
    return result
