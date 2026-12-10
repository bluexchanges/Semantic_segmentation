"""Organized project CLI. Importing it never initializes or trains a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

MODES = ('head_only', 'full_finetune')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def safe_child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path leaves project: {relative}')
    return path

def find_root(explicit=None):
    for path in ([Path(explicit)] if explicit else [Path(__file__).resolve().parents[2], Path.cwd()]):
        if (path / 'bundle_manifest.json').is_file():
            return path.resolve()
    raise FileNotFoundError('Project not found; pass --root PATH')

def verify(root):
    manifest = read(root / 'bundle_manifest.json')
    for item in manifest['files']:
        path = safe_child(root, item['path'])
        if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError(f'Missing or changed file: {item["path"]}')
    print(f'Verified {len(manifest["files"])} source/data/checkpoint files; no model executed.')

def workspace(root, which):
    return root / 'models' if which == 'archived' else root / 'models/new'

def output_root(root, which):
    return root / 'outputs' if which == 'archived' else root / 'outputs/new'

def activate(root, which):
    os.environ['SEMANTIC_HEAD_ROOT'] = str(root)
    os.environ['SEMANTIC_HEAD_RUN'] = which
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.set_num_threads(8)

def summary(root, which, modes):
    manifest = read(root / 'data/splits/prepared.json')
    counts = manifest['stats']['test']['pixel_counts']
    print(f'Experiment 09 ({which}) | seed 42 | 30 internal test images')
    for mode in modes:
        saved = read(output_root(root, which) / 'test' / mode / 'metrics.json')
        if saved['provenance']['split_hashes'] != manifest['split_hashes']:
            raise ValueError('Test split mismatch')
        scores = saved['metrics']
        if scores['valid_pixels'] != sum(counts):
            raise ValueError('Test pixel count mismatch')
        fw = sum(n * iou for n, iou in zip(counts, scores['iou'])) / sum(counts)
        print(f'{mode}: mIoU={scores["miou"]*100:.2f}% | fwIoU={fw*100:.2f}% | '
              f'loss={scores["loss"]:.4f} | best epoch={saved["provenance"]["best_epoch"]}')

def predict(root, which, args, modes):
    activate(root, which)
    import numpy as np
    from PIL import Image
    import torch
    from .data import VOC, native, loader
    from .experiment import protocol_hashes
    from .model import build_model
    from .report import read_run, load_run_model
    from fpn_experiment.runtime import configure
    from fpn_experiment.visuals import overlay
    configure('cpu', 42)
    splits, rows, manifest = native.verify_prepared()
    selected = splits[args.split][:args.limit]
    hashes = protocol_hashes()
    destination = root / 'outputs/predictions' / which / args.split
    destination.mkdir(parents=True, exist_ok=True)
    provenance = dict(run=which, split=args.split, selected_ids=selected, seed=42, modes={},
                      batching='Original full-split aspect-ratio buckets; crop padding before argmax',
                      warning='Qualitative predictions only; no new test metric is claimed.')
    with torch.inference_mode():
        for mode in modes:
            run = read_run(workspace(root, which), mode)
            model, checkpoint_hash = load_run_model(run, mode, workspace(root, which), manifest, build_model, hashes)
            output = destination / mode
            output.mkdir(exist_ok=True)
            remaining = set(selected)
            for batch in loader(splits[args.split], rows, torch.Generator().manual_seed(42)):
                if not remaining.intersection(batch['image_ids']):
                    continue
                logits = model(batch['images'])
                for low, (h, w), image_id in zip(logits, batch['sizes'], batch['image_ids']):
                    if image_id not in remaining:
                        continue
                    if not torch.isfinite(low).all():
                        raise FloatingPointError('Nonfinite prediction logits')
                    mask = low[:, :h, :w].argmax(0).numpy().astype(np.uint8)
                    Image.fromarray(mask).save(output / f'{image_id}_mask.png')
                    with Image.open(VOC / 'JPEGImages' / f'{image_id}.jpg') as image:
                        painted = overlay(image.convert('RGB'), mask)
                    Image.fromarray(painted).save(output / f'{image_id}_overlay.png')
                    remaining.remove(image_id)
                    print(f'{mode}: {image_id}', flush=True)
                if not remaining:
                    break
            if remaining:
                raise ValueError(f'Missing predictions: {sorted(remaining)}')
            provenance['modes'][mode] = dict(checkpoint_sha256=checkpoint_hash, best_epoch=run['best']['epoch'])
            del model
    (destination / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    print(f'Saved masks and overlays: {destination}')

def parser():
    p = argparse.ArgumentParser(description='ResNet50 Semantic FPN; organized src/data/models/outputs; seed 42; CPU')
    p.add_argument('command', choices=['verify', 'summary', 'status', 'check', 'prepare', 'preflight', 'train', 'report', 'test', 'predict'])
    p.add_argument('--root')
    p.add_argument('--mode', choices=[*MODES, 'both'], default='both')
    p.add_argument('--run', choices=['archived', 'new'])
    p.add_argument('--seed', type=int, choices=[42], default=42)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--limit', type=int, default=30)
    return p

def main(argv=None):
    args = parser().parse_args(argv)
    try:
        root = find_root(args.root)
        which = args.run or ('new' if args.command in ('prepare', 'train', 'preflight') else 'archived')
        modes = MODES if args.mode == 'both' else (args.mode,)
        if args.resume and args.command != 'train':
            raise ValueError('--resume applies only to train')
        if args.limit < 1:
            raise ValueError('--limit must be positive')
        if args.command == 'verify':
            verify(root)
        elif args.command == 'summary':
            summary(root, which, modes)
        elif args.command == 'status':
            for mode in modes:
                path = workspace(root, which) / mode / 'status.json'
                print(path.read_text(encoding='utf-8') if path.exists() else f'{mode}: not_started')
        elif args.command == 'check':
            env = dict(os.environ, SEMANTIC_HEAD_ROOT=str(root), SEMANTIC_HEAD_RUN=which)
            return subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', str(root / 'tests'), '-v'], cwd=root, env=env)
        elif args.command in ('prepare', 'train', 'preflight'):
            if which != 'new':
                raise ValueError('Archived runs are preserved; use prepare then train --run new')
            activate(root, 'new')
            from .experiment import prepare, engine, preflight_is_current
            if args.command == 'prepare':
                prepare()
            else:
                runner = engine()
                if args.command == 'preflight' or not preflight_is_current():
                    runner.preflight()
                if args.command == 'train':
                    for mode in modes:
                        restore = args.resume and (workspace(root, 'new') / mode / 'last.pt').is_file()
                        if args.resume and not restore and len(modes) == 1:
                            raise FileNotFoundError('No last.pt exists for this new run')
                        runner.fit(mode, resume=restore)
        elif args.command == 'predict':
            predict(root, which, args, modes)
        else:
            activate(root, which)
            from .report import render, final_test
            if args.command == 'test':
                final_test(modes)
            else:
                for mode in modes:
                    render(mode)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1
