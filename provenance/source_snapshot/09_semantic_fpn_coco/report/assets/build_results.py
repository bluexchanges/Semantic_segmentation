"""Build report figures from saved 09 histories/masks; no model loading or training."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pypdfium2 as pdfium
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Circle, Drawing, Line, String
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ASSETS = Path(__file__).resolve().parent
REPORT = ASSETS.parent
EXPERIMENT = REPORT.parent
REPO = EXPERIMENT.parent
VOC = REPO / '01_raw_data/VOCdevkit/VOC2012'
MODES = ('head_only', 'full_finetune')
SAMPLES = ('2007_000584', '2007_004476', '2008_000626', '2008_002066')
NAMES = ('Background', 'Bottle', 'Chair', 'Dining table', 'Potted plant', 'Sofa', 'TV/Monitor')
COLORS = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25],
                   [0, 130, 200], [245, 130, 48], [145, 30, 180]], dtype=np.uint8)
FONT = 'Helvetica'
if Path('C:/Windows/Fonts/arial.ttf').exists():
    pdfmetrics.registerFont(TTFont('ReportArial', 'C:/Windows/Fonts/arial.ttf'))
    FONT = 'ReportArial'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remap(raw):
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[[5, 9, 11, 16, 18, 20]] = np.arange(1, 7)
    lookup[255] = 255
    return lookup[raw]


def rasterize(pdf_bytes, destination):
    document = pdfium.PdfDocument(pdf_bytes)
    page = document[0]
    bitmap = page.render(scale=1.5)
    bitmap.to_pil().save(destination)
    bitmap.close()
    page.close()
    document.close()


def paint(image, mask):
    pixels = np.asarray(image.convert('RGB'))
    output = pixels.copy()
    foreground = (mask > 0) & (mask < 7)
    output[foreground] = (.45 * pixels[foreground] + .55 * COLORS[mask[foreground]]).astype(np.uint8)
    output[mask == 255] = [255, 0, 255]
    return Image.fromarray(output)


def learning_curves(histories, summary):
    drawing = Drawing(1200, 370)
    blue, orange = HexColor('#2563a6'), HexColor('#d97706')
    light_blue, light_orange = HexColor('#799fc7'), HexColor('#e5ad6b')
    panels = [
        ('mIoU (%)', 'val_miou', 0, 100, 20),
        ('Validation loss', 'val_loss', 0, .85, .2),
        ('Train - validation mIoU (points)', 'train_val_gap', 0, 40, 10),
    ]
    for panel, (title, field, minimum, maximum, step) in enumerate(panels):
        x, y, width, height = 54 + panel * 400, 92, 324, 220
        plot = LinePlot()
        plot.x, plot.y, plot.width, plot.height = x, y, width, height
        scale = 1 if field == 'val_loss' else 100
        data = [[(row['epoch'], row[field] * scale) for row in histories[mode]] for mode in MODES]
        if field == 'val_miou':
            data += [[(row['epoch'], row['train_eval_miou'] * 100) for row in histories[mode]] for mode in MODES]
        plot.data = data
        plot.xValueAxis.valueMin, plot.xValueAxis.valueMax = 0, 40
        plot.xValueAxis.valueStep = 10
        plot.yValueAxis.valueMin, plot.yValueAxis.valueMax = minimum, maximum
        plot.yValueAxis.valueStep = step
        for axis in (plot.xValueAxis, plot.yValueAxis):
            axis.labels.fontName, axis.labels.fontSize = FONT, 11
            axis.strokeColor = HexColor('#64748b')
        plot.yValueAxis.visibleGrid = True
        plot.yValueAxis.gridStrokeColor = HexColor('#e2e8f0')
        for line, color in enumerate((blue, orange, light_blue, light_orange)[:len(data)]):
            plot.lines[line].strokeColor = color
            plot.lines[line].strokeWidth = 1.8
            if line > 1:
                plot.lines[line].strokeDashArray = [5, 3]
        drawing.add(plot)
        drawing.add(String(x + width / 2, 337, title, fontName=FONT, fontSize=13, textAnchor='middle'))
        drawing.add(String(x + width / 2, 57, 'Epoch', fontName=FONT, fontSize=11, textAnchor='middle'))
        if field == 'val_miou':
            for index, mode in enumerate(MODES):
                best = summary[mode]
                px = x + best['best_epoch'] / 40 * width
                py = y + best['val_miou'] * height
                drawing.add(Circle(px, py, 3.5, fillColor=(blue, orange)[index], strokeColor=None))
                label = f"{'AB'[index]}: {best['val_miou'] * 100:.2f}%"
                drawing.add(String(px, py + (12 if index == 0 else -19), label,
                                   fontName=FONT, fontSize=10, textAnchor='middle'))
    labels = [('A validation', blue, False), ('B validation', orange, False),
              ('A train (eval)', light_blue, True), ('B train (eval)', light_orange, True)]
    for index, (label, color, dashed) in enumerate(labels):
        x = 70 + index * 295
        drawing.add(Line(x, 23, x + 27, 23, strokeColor=color, strokeWidth=2,
                         strokeDashArray=[5, 3] if dashed else None))
        drawing.add(String(x + 35, 19, label, fontName=FONT, fontSize=12))
    renderSVG.drawToFile(drawing, str(ASSETS / 'results_ab_learning_curves.svg'))
    rasterize(renderPDF.drawToString(drawing), ASSETS / 'results_ab_learning_curves.png')


def qualitative(source_hashes, *, samples=SAMPLES, prediction_root=REPORT,
                mask_subdir='overlays', filename='results_ab_segmentation.png'):
    stream = io.BytesIO()
    width, height = 1280, 1120
    page = canvas.Canvas(stream, pagesize=(width, height))
    page.setFillColorRGB(1, 1, 1)
    page.rect(0, 0, width, height, fill=1, stroke=0)
    page.setFillColorRGB(.1, .1, .1)
    page.setFont(FONT, 17)
    for index, title in enumerate(('Original', 'Ground truth', '09A - Head-only', '09B - Full fine-tuning')):
        page.drawCentredString(160 + 320 * index, height - 27, title)
    for row, image_id in enumerate(samples):
        image_path = VOC / 'JPEGImages' / f'{image_id}.jpg'
        target_path = VOC / 'SegmentationClass' / f'{image_id}.png'
        source_hashes[str(image_path.relative_to(REPO))] = digest(image_path)
        source_hashes[str(target_path.relative_to(REPO))] = digest(target_path)
        image = Image.open(image_path).convert('RGB')
        target = remap(np.array(Image.open(target_path)))
        panels = [image, paint(image, target)]
        for mode in MODES:
            mask_path = prediction_root / mode / mask_subdir / f'{image_id}_mask.png'
            prediction = np.array(Image.open(mask_path))
            assert prediction.shape == target.shape and np.isin(prediction, np.arange(7)).all()
            panels.append(paint(image, prediction))
            source_hashes[str(mask_path.relative_to(REPO))] = digest(mask_path)
        for col, panel in enumerate(panels):
            page.setFillColorRGB(.15, .15, .15)
            page.setFont(FONT, 10)
            top = height - 52 - row * 250
            page.drawCentredString(160 + 320 * col, top, image_id)
            scale = min(300 / panel.width, 225 / panel.height)
            draw_width, draw_height = panel.width * scale, panel.height * scale
            page.drawImage(ImageReader(panel), 10 + col * 320 + (300 - draw_width) / 2,
                           top - 6 - 225 + (225 - draw_height) / 2,
                           width=draw_width, height=draw_height)
    for index, name in enumerate(NAMES[1:]):
        x = 36 + index * 205
        rgb = COLORS[index + 1] / 255
        page.setFillColorRGB(*rgb)
        page.rect(x, 42, 13, 13, fill=1, stroke=0)
        page.setFillColorRGB(.1, .1, .1)
        page.setFont(FONT, 11)
        page.drawString(x + 20, 43, name)
    page.setFont(FONT, 11)
    page.drawCentredString(width / 2, 18, 'Magenta in ground truth: ignored pixels (not scored).')
    page.save()
    rasterize(stream.getvalue(), ASSETS / filename)


def main():
    comparison_path = REPORT / 'ab_comparison.json'
    comparison = read(comparison_path)
    summary = comparison['validation']
    split_dir = REPO / '07_fpn_expanded/splits'
    ids = (split_dir / 'val.txt').read_text().split()
    manifest = read(split_dir / 'prepared.json')
    assert len(ids) == 30 and set(SAMPLES) <= set(ids)
    assert digest(split_dir / 'val.txt') == manifest['split_hashes']['val']
    counts = np.zeros(7, dtype=np.int64)
    sources = {str(comparison_path.relative_to(REPO)): digest(comparison_path)}
    for image_id in ids:
        path = VOC / 'SegmentationClass' / f'{image_id}.png'
        target = remap(np.array(Image.open(path)))
        counts += np.bincount(target[target != 255], minlength=7)
        sources[str(path.relative_to(REPO))] = digest(path)
    assert counts.tolist() == manifest['stats']['val']['pixel_counts']
    frequencies = counts / counts.sum()
    metrics, histories = {}, {}
    for mode in MODES:
        detail_path = REPORT / mode / 'comparison.json'
        detail = read(detail_path)
        assert detail['split_hashes'] == manifest['split_hashes']
        history_path = EXPERIMENT / 'runs/seed_42' / mode / 'history.json'
        status = read(history_path.parent / 'status.json')
        history = read(history_path)
        best = max(history, key=lambda row: row['val_miou'])
        assert status['status'] == 'completed'
        assert best['epoch'] == status['best_epoch'] == summary[mode]['best_epoch']
        assert best['val_miou'] == summary[mode]['val_miou']
        assert best['val_iou'] == summary[mode]['val_iou']
        histories[mode] = history
        sources[str(history_path.relative_to(REPO))] = digest(history_path)
        sources[str(detail_path.relative_to(REPO))] = digest(detail_path)
        metrics[mode] = dict(miou=best['val_miou'], fwiou=float(frequencies @ np.array(best['val_iou'])),
                             class_iou=best['val_iou'], best_epoch=best['epoch'],
                             train_eval_miou=best['train_eval_miou'], val_loss=best['val_loss'],
                             epochs=len(history), trainable_params=summary[mode]['trainable_params'],
                             checkpoint_sha256=detail['checkpoint_sha256'])
    extra = read(REPO / 'outputs/extra_metrics/validation_metrics.json')
    assert extra['split_hashes'] == manifest['split_hashes']
    assert extra['runs']['09B']['checkpoint_sha256'] == metrics['full_finetune']['checkpoint_sha256']
    assert abs(extra['runs']['09B']['fwiou'] - metrics['full_finetune']['fwiou']) < 1e-12
    learning_curves(histories, summary)
    qualitative(sources)
    result = dict(seed=42, split='validation', image_count=len(ids), test_evaluated=False,
                  validation_pixel_counts=counts.tolist(), class_order=NAMES,
                  fwiou_method='GT frequency-weighted IoU from saved best-epoch class IoUs; ignore 255',
                  qualitative_ids=SAMPLES, metrics=metrics, source_sha256=sources)
    (ASSETS / 'results_statistics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(metrics=metrics, background_frequency=float(frequencies[0])), ensure_ascii=False))


def summarize_test():
    """Derive test fwIoU from saved test class IoUs and test GT frequencies."""
    split_dir = REPO / '07_fpn_expanded/splits'
    manifest = read(split_dir / 'prepared.json')
    ids = (split_dir / 'test.txt').read_text().split()
    assert len(ids) == 30
    assert digest(split_dir / 'test.txt') == manifest['split_hashes']['test']
    counts = np.zeros(7, dtype=np.int64)
    sources = {}
    for image_id in ids:
        path = VOC / 'SegmentationClass' / f'{image_id}.png'
        target = remap(np.array(Image.open(path)))
        counts += np.bincount(target[target != 255], minlength=7)
        sources[str(path.relative_to(REPO))] = digest(path)
    assert counts.tolist() == manifest['stats']['test']['pixel_counts']
    frequencies = counts / counts.sum()
    validation = read(ASSETS / 'results_statistics.json')
    metrics = {}
    for mode in MODES:
        path = EXPERIMENT / 'test' / mode / 'metrics.json'
        stored = read(path)
        provenance, measured = stored['provenance'], stored['metrics']
        assert provenance['split'] == 'test' and provenance['seed'] == 42
        assert provenance['image_count'] == len(ids)
        assert provenance['split_hashes'] == manifest['split_hashes']
        assert provenance['selected_by'] == 'validation_miou'
        assert provenance['checkpoint_sha256'] == validation['metrics'][mode]['checkpoint_sha256']
        assert measured['valid'] and measured['valid_pixels'] == int(counts.sum())
        assert abs(float(np.mean(measured['iou'])) - measured['miou']) < 1e-12
        metrics[mode] = dict(**measured, fwiou=float(frequencies @ np.array(measured['iou'])),
                             best_epoch=provenance['best_epoch'], checkpoint_sha256=provenance['checkpoint_sha256'])
        sources[str(path.relative_to(REPO))] = digest(path)
    result = dict(seed=42, split='test', image_count=len(ids), test_evaluated=True,
                  test_pixel_counts=counts.tolist(), class_order=NAMES,
                  fwiou_method='GT frequency-weighted IoU from saved final test class IoUs; ignore 255',
                  metrics=metrics, source_sha256=sources)
    (ASSETS / 'test_statistics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(metrics=metrics, background_frequency=float(frequencies[0])), ensure_ascii=False))


def test_figure():
    prediction_root = ASSETS / 'test_predictions'
    provenance = read(prediction_root / 'provenance.json')
    test_ids = (REPO / '07_fpn_expanded/splits/test.txt').read_text().split()
    assert provenance['split'] == 'test' and provenance['selected_ids'] == test_ids[:4]
    sources = {}
    for mode in MODES:
        stored = read(EXPERIMENT / 'test' / mode / 'metrics.json')
        entry = provenance['modes'][mode]
        assert entry['replay_matches_saved_test']
        assert entry['checkpoint_sha256'] == stored['provenance']['checkpoint_sha256']
        for image_id in provenance['selected_ids']:
            path = prediction_root / mode / f'{image_id}_mask.png'
            assert digest(path) == entry['predictions'][image_id]['mask_sha256']
    qualitative(sources, samples=provenance['selected_ids'], prediction_root=prediction_root,
                mask_subdir='', filename='results_ab_test_segmentation.png')
    figure_sources = dict(split='test', qualitative_ids=provenance['selected_ids'],
                          figure_sha256=digest(ASSETS / 'results_ab_test_segmentation.png'),
                          source_sha256=sources)
    (prediction_root / 'figure_sources.json').write_text(
        json.dumps(figure_sources, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Created results_ab_test_segmentation.png from verified test predictions.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--test-summary']:
        summarize_test()
    elif sys.argv[1:] == ['--test-figure']:
        test_figure()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Usage: build_results.py [--test-summary | --test-figure]')
