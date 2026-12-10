"""Run the migrated 09 CLI with its locked CPU thread count and environment."""
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1] / "09_semantic_fpn_coco_local"


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    lock_path = ROOT / "experiment.lock.json"
    if not lock_path.exists():
        raise FileNotFoundError("Prepare the environment first: python tools/migrate_09_environment.py prepare")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    provenance = json.loads((ROOT / "provenance/migration.json").read_text(encoding="utf-8"))
    import hashlib
    if hashlib.sha256(lock_path.read_bytes()).hexdigest() != provenance["new_lock_sha256"]:
        raise ValueError("Local lock differs from migration provenance")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT.parent / "06_fpn_experiment/src"))
    import torch
    from fpn_experiment.runtime import configure, environment
    torch.set_num_threads(lock["config"]["environment"]["torch_threads"])
    configure("cpu", 42)
    if environment("cpu") != lock["config"]["environment"]:
        raise ValueError("Current environment differs from the migrated lock; do not edit the lock to bypass it")
    sys.argv = [str(ROOT / "run.py"), *args]
    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
