"""Explicit user-invoked R50-COCO Semantic FPN trial; imports never start training."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
MODES = ("head_only", "full_finetune")


def check():
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "checks"), "-v"])
    if result.returncode:
        raise RuntimeError("Semantic FPN checks failed; training not started")


def train(modes, *, resume):
    from semantic_data import native
    from semantic_experiment import engine, preflight_is_current
    native.verify_prepared()
    check()
    runner = engine()
    if not preflight_is_current():
        print("Technical preflight: temporary models/backward batches are discarded; this may take longer on CPU than R18.", flush=True)
        runner.preflight()
    print("Experiment 09: ResNet50 + Semantic FPN, official COCO weights, new 7-class classifier.", flush=True)
    print("A/B start from identical pretrained tensors/classifier seed; train/val/best are mIoU, not loss.", flush=True)
    for mode in modes:
        folder = ROOT / "runs/seed_42" / mode
        restore = resume and (folder / "last.pt").exists()
        if resume and not restore and len(modes) == 1:
            raise FileNotFoundError("No checkpoint from experiment 09 exists for --resume")
        runner.fit(mode, resume=restore)
    print("Next: python .\\09_semantic_fpn_coco\\run.py report --mode both", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Semantic FPN R50 COCO; 700 native images; CPU; seed 42")
    parser.add_argument("command", choices=("check", "preflight", "train", "report", "test", "status"))
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    modes = MODES if args.mode == "both" else (args.mode,)
    if args.command == "check":
        check()
    elif args.command == "status":
        for mode in modes:
            path = ROOT / "runs/seed_42" / mode / "status.json"
            print(path.read_text(encoding="utf-8") if path.exists() else f"{mode}: not_started")
    elif args.command == "preflight":
        check()
        from semantic_experiment import engine
        engine().preflight()
    elif args.command == "train":
        train(modes, resume=args.resume)
    else:
        from semantic_report import render, final_test
        if args.command == "test":
            final_test(modes)
        else:
            for mode in modes:
                render(mode)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
