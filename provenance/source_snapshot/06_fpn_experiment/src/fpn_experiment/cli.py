import argparse
import json
import subprocess
import sys
from pathlib import Path
from .config import MODES, SEEDS, run_plan
from .io import EXPERIMENT, VOC, WEIGHTS, json_write


def parser():
    root = argparse.ArgumentParser(description="ResNet18 + FPN: explicit, visible, single-step commands")
    root.add_argument("--debug", action="store_true", help="Show full traceback on an error")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("doctor", "prepare", "preflight", "train", "evaluate", "report"):
        sub = commands.add_parser(name)
        sub.add_argument("--device", default="cuda", help="cuda, cuda:0 or cpu; no silent fallback")
        sub.add_argument("--voc-root", type=Path, default=VOC)
        sub.add_argument("--splits", type=Path, default=EXPERIMENT / "splits")
        sub.add_argument("--weights", type=Path, default=WEIGHTS)
        if name == "doctor":
            sub.set_defaults(device="auto")
        if name == "train":
            sub.add_argument("--mode", choices=MODES, required=True)
            sub.add_argument("--seed", type=int, choices=SEEDS, required=True)
            sub.add_argument("--max-epochs", type=int, default=None)
            sub.add_argument("--config", type=Path, default=EXPERIMENT / "configs/baseline.json")
            sub.add_argument("--resume", action="store_true")
    plan = commands.add_parser("plan", help="Print six commands; do not execute any of them")
    plan.add_argument("--device", default="cuda")
    progress = commands.add_parser("progress", help="Read saved status/metrics; do not train")
    progress.add_argument("--plot", action="store_true", help="Save curves from existing history")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "plan":
            for cfg in run_plan():
                print(f"python .\\06_fpn_experiment\\run.py train "
                      f"--mode {cfg['mode']} --seed {cfg['seed']} --device {args.device}")
            return 0
        if args.command == "progress":
            from .io import json_read
            histories = {}
            for seed in SEEDS:
                for mode in MODES:
                    directory = EXPERIMENT / "runs" / f"seed_{seed}" / mode
                    status = json_read(directory / "status.json") if (directory / "status.json").exists() else {"status": "not_started"}
                    history = json_read(directory / "history.json") if (directory / "history.json").exists() else []
                    histories[mode, seed] = history
                    last = history[-1] if history else {}
                    print(f"seed={seed} {mode:14s} {status['status']:12s} "
                          f"epoch={last.get('epoch', 0)} val_mIoU={last.get('val_miou', 'N/A')} "
                          f"best={status.get('best_val_miou', 'N/A')}")
            if args.plot:
                from .visuals import plot_histories
                path = EXPERIMENT / "checks/progress.png"
                plot_histories(histories, path)
                print(f"Saved progress plot: {path}")
            return 0
        if args.command == "doctor":
            from .runtime import configure, environment
            from .io import sha256
            device = configure(args.device, 42)
            result = environment(device)
            result.update(voc_exists=args.voc_root.is_dir(),
                          pretrained_exists=args.weights.is_file(),
                          pretrained_sha256=sha256(args.weights) if args.weights.is_file() else None)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            json_write(EXPERIMENT / "checks/environment.json", result)
            frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                    capture_output=True, text=True, timeout=30)
            if frozen.returncode == 0:
                (EXPERIMENT / "requirements.lock.txt").write_text(frozen.stdout, encoding="utf-8")
                print("Saved exact installed versions: 06_fpn_experiment/requirements.lock.txt")
            return 0
        if args.command == "prepare":
            from .workflow import prepare
            prepare(args.voc_root, args.splits)
        elif args.command == "preflight":
            from .workflow import verify_prepared, preflight
            verify_prepared(args.voc_root, args.splits)
            preflight(args.device, args.weights, args.splits)
        elif args.command == "train":
            from .workflow import fit
            fit(mode=args.mode, seed=args.seed, device=args.device, voc=args.voc_root,
                split_dir=args.splits, weights=args.weights, max_epochs=args.max_epochs,
                config_file=args.config, resume=args.resume)
        elif args.command == "evaluate":
            from .results import evaluate_runs
            evaluate_runs(voc=args.voc_root, split_dir=args.splits,
                          weights=args.weights, device=args.device)
        elif args.command == "report":
            from .results import render_report
            render_report(voc=args.voc_root, split_dir=args.splits,
                          weights=args.weights, device=args.device)
        return 0
    except KeyboardInterrupt:
        return 130
    except ImportError as error:
        if args.debug:
            raise
        print(f"Missing/incompatible dependency: {error}\n"
              "Use the Windows Python environment in 06_fpn_experiment/README.md.",
              file=sys.stderr)
        return 2
    except Exception as error:
        if args.debug:
            raise
        print(f"{type(error).__name__}: {error}\n"
              "No automatic configuration changes were applied. Use --debug before the command for a traceback.",
              file=sys.stderr)
        return 1
