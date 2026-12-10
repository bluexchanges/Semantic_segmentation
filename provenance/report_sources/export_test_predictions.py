"""Replay final test batches to export real predictions; never trains a model."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parents[1]
sys.path.insert(0, str(ROOT))

from semantic_data import VOC, native, loader
from semantic_experiment import protocol_hashes
from semantic_model import build_model
from semantic_report import load_run_model, read_run
from fpn_experiment.metrics import SegmentationMetrics, cross_entropy_sum
from fpn_experiment.runtime import configure
from fpn_experiment.visuals import overlay
import torch


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main():
    configure('cpu', 42)
    lock = read(ROOT / 'experiment.lock.json')
    torch.set_num_threads(lock['config']['environment']['torch_threads'])
    splits, rows, manifest = native.verify_prepared()
    selected = splits['test'][:4]
    hashes = protocol_hashes()
    result = dict(split='test', seed=42, image_count=len(splits['test']), selected_ids=selected,
                  selection='First four IDs in frozen test.txt, independent of predictions',
                  split_hashes=manifest['split_hashes'], modes={})
    output = ASSETS / 'test_predictions'
    output.mkdir(parents=True, exist_ok=True)
    for mode in ('head_only', 'full_finetune'):
        original_path = ROOT / 'test' / mode / 'metrics.json'
        expected = read(original_path)
        original_hash = digest(original_path)
        run = read_run(ROOT, mode)
        model, checkpoint_hash = load_run_model(run, mode, ROOT, manifest, build_model, hashes)
        assert checkpoint_hash == expected['provenance']['checkpoint_sha256']
        assert expected['provenance']['split_hashes'] == manifest['split_hashes']
        destination = output / mode
        destination.mkdir(parents=True, exist_ok=True)
        meter, loss_sum, pixels = SegmentationMetrics(), 0.0, 0
        saved = {}
        batches = loader(splits['test'], rows, torch.Generator().manual_seed(42))
        print(f'{mode}: exporting from best epoch {run["best"]["epoch"]}', flush=True)
        for index, batch in enumerate(batches, 1):
            logits = model(batch['images'])
            for low, target, (h, w), image_id in zip(
                    logits, batch['native_targets'], batch['sizes'], batch['image_ids']):
                native_logits = low[:, :h, :w]
                if not torch.isfinite(native_logits).all().item():
                    raise FloatingPointError('Nonfinite test logits')
                loss, count = cross_entropy_sum(native_logits, target)
                loss_sum += float(loss.item())
                pixels += count
                prediction = native_logits.argmax(0)
                meter.update(prediction, target)
                if image_id in selected:
                    mask = prediction.numpy().astype(np.uint8)
                    mask_path = destination / f'{image_id}_mask.png'
                    overlay_path = destination / f'{image_id}_overlay.png'
                    Image.fromarray(mask).save(mask_path)
                    with Image.open(VOC / 'JPEGImages' / f'{image_id}.jpg') as image:
                        Image.fromarray(overlay(image, mask)).save(overlay_path)
                    saved[image_id] = dict(mask_sha256=digest(mask_path), overlay_sha256=digest(overlay_path))
            print(f'{mode}: batch {index}/{len(batches)}', flush=True)
        actual = {**meter.compute(), 'loss': loss_sum / pixels, 'valid_pixels': pixels}
        assert actual['valid'] and pixels == expected['metrics']['valid_pixels']
        for key in ('miou', 'pixel_accuracy'):
            assert abs(actual[key] - expected['metrics'][key]) < 1e-12, (mode, key, actual[key])
        assert np.allclose(actual['iou'], expected['metrics']['iou'], atol=1e-12, rtol=0)
        assert abs(actual['loss'] - expected['metrics']['loss']) < 1e-7
        assert set(saved) == set(selected)
        assert digest(original_path) == original_hash
        result['modes'][mode] = dict(best_epoch=run['best']['epoch'], checkpoint_sha256=checkpoint_hash,
                                     original_test_metrics_sha256=original_hash,
                                     replay_matches_saved_test=True, replay_metrics=actual, predictions=saved)
        print(f'{mode}: saved test replay matched; mIoU={actual["miou"] * 100:.2f}%', flush=True)
        del model
    (output / 'provenance.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Export complete: {output}', flush=True)


if __name__ == '__main__':
    main()
