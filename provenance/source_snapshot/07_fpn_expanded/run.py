"""Expanded pilot entry point, kept outside the frozen baseline package."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT.parent/"06_fpn_experiment/src"))


def check():
    result=subprocess.run([sys.executable,"-m","unittest","discover","-s",str(ROOT/"checks"),"-v"])
    if result.returncode:
        raise RuntimeError("Native geometry checks failed")


def main():
    parser=argparse.ArgumentParser(description="700 real photos, native-resolution FPN paired pilot")
    parser.add_argument("command",choices=("prepare","check","preflight","train","pilot","report","status"))
    parser.add_argument("--mode",choices=("head_only","full_finetune"))
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.command=="check":
        check()
        return
    if args.command=="status":
        import json
        for mode in ("head_only","full_finetune"):
            path=ROOT/"runs/seed_42"/mode/"status.json"
            print(path.read_text(encoding="utf-8") if path.exists() else f"{mode}: not_started")
        return
    from expanded_data import prepare
    from expanded_train import preflight,fit
    if args.command=="prepare":
        prepare(700)
    elif args.command=="preflight":
        check()
        preflight()
    elif args.command=="train":
        if args.mode is None: parser.error("--mode required for train")
        fit(args.mode,resume=args.resume)
    elif args.command=="pilot":
        check()
        prepare(700)
        preflight()
        for mode in ("head_only","full_finetune"):
            fit(mode,resume=args.resume)
        from analysis_report import report
        report()
    else:
        from analysis_report import report
        report()


if __name__=="__main__":
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,"reconfigure"): stream.reconfigure(encoding="utf-8")
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
