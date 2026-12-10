"""Explicit user-invoked ColorJitter experiment; importing starts no training."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "06_fpn_experiment/src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def check():
    result = subprocess.run([sys.executable, "-m", "unittest", "discover",
                             "-s", str(ROOT / "checks"), "-v"])
    if result.returncode:
        raise RuntimeError("ColorJitter contract checks failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description="700 native images + mild ColorJitter; CPU; seed 42")
    parser.add_argument("command", choices=("check", "preflight", "train", "report", "status"))
    parser.add_argument("--mode", choices=("head_only", "full_finetune"), default="full_finetune")
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "check":
        check()
        return 0
    if args.command == "status":
        import json
        for mode in ("head_only", "full_finetune"):
            path = ROOT / "runs/seed_42" / mode / "status.json"
            print(path.read_text(encoding="utf-8") if path.exists() else f"{mode}: not_started")
        return 0
    if args.command == "report":
        from report import render
        render(args.mode)
        return 0
    from color_data import native
    from experiment import engine, preflight_is_current
    # Same 700 IDs and frozen 30/30 heldouts; never regenerate/reselect data.
    native.verify_prepared()
    if args.command == "preflight":
        check()
        engine().preflight()
        return 0
    check()
    if not preflight_is_current():
        print("Running discarded technical preflight batches before the user-requested training.", flush=True)
        engine().preflight()
    print("Experiment 08: mild RGB ColorJitter, same native geometry/loss/LRs as experiment 07.", flush=True)
    print("Fresh ImageNet initialization; --resume only restores checkpoints from experiment 08.", flush=True)
    engine().fit(args.mode, resume=args.resume)
    print(f"Next: python .\\08_fpn_colorjitter\\run.py report --mode {args.mode}", flush=True)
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
