"""Validation comparison and explicitly requested final test, with no test-time tuning."""
from semantic_data import ROOT, PARENT, VOC, native, loader
from semantic_experiment import protocol_hashes, color_experiment
from semantic_model import build_model
import numpy as np
from PIL import Image
import torch
from fpn_experiment.checkpoint import read_checkpoint
from fpn_experiment.data import remap_mask
from fpn_experiment.io import json_read, json_write, sha256
from fpn_experiment.model import build_model as old_model
from fpn_experiment.runtime import configure
from fpn_experiment.visuals import overlay, _plt, NAMES
from expanded_train import evaluate_native

MODES = ("head_only", "full_finetune")


def read_run(root, mode, *, optional=False):
    folder = root / "runs/seed_42" / mode
    path = folder / "status.json"
    if not path.exists() or json_read(path)["status"] != "completed":
        if optional:
            return None
        raise ValueError(f"{root.name}/{mode} has not completed")
    status = json_read(path)
    history = json_read(folder / "history.json")
    best = next(row for row in history if row["epoch"] == status["best_epoch"])
    if abs(best["val_miou"] - status["best_val_miou"]) > 1e-12:
        raise ValueError("Best validation epoch/history/status disagree")
    if best["val_miou"] != max(row["val_miou"] for row in history):
        raise ValueError("Recorded best checkpoint is not the raw validation maximum")
    return dict(folder=folder, status=status, history=history, best=best,
                config=json_read(folder / "config.json"))


def verify_run_lock(root, manifest, *, current_hashes):
    expected = dict(current_hashes, data=manifest["selected_data_sha256"], **manifest["split_hashes"])
    lock = json_read(root / "experiment.lock.json")
    if lock["source_hashes"] != expected:
        raise ValueError(f"{root.name}: source/data/split differs from the training lock")
    return lock


def load_run_model(run, mode, root, manifest, factory, current_hashes):
    lock = verify_run_lock(root, manifest, current_hashes=current_hashes)
    config = run["config"]
    if config.get("mode") != mode or config.get("seed") != 42:
        raise ValueError("Unexpected mode/seed in config")
    if {k: v for k, v in config.items() if k not in ("mode", "seed")} != lock["config"]:
        raise ValueError("Run config differs from the experiment lock")
    path = run["folder"] / "best.pt"
    payload = read_checkpoint(path)
    if (payload["epoch"] != run["best"]["epoch"] or payload["config"] != config
            or payload["source_hashes"] != lock["source_hashes"]):
        raise ValueError("Best checkpoint metadata inconsistent")
    # The entire fine-tuned state is loaded below, so pretrained files are not reapplied.
    model = factory(mode=mode, seed=42, weights_path=None)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), sha256(path)


def validate_comparison_configs(before, after):
    allowed = {"head_type", "protocol", "architecture", "pretrained_weights", "normalization", "environment"}
    if {k: v for k, v in before.items() if k not in allowed} != {
            k: v for k, v in after.items() if k not in allowed}:
        raise ValueError("Unexpected data/augmentation/optimizer differences from experiment 08")


def summarize(run):
    best, status = run["best"], run["status"]
    return dict(best_epoch=best["epoch"], val_miou=best["val_miou"], val_iou=best["val_iou"],
                val_loss=best["val_loss"], train_eval_miou=best["train_eval_miou"],
                gap=best["train_val_gap"], epochs=status["epoch"],
                stop_reason=status["stop_reason"], elapsed_seconds=status["elapsed_seconds"],
                trainable_params=status["trainable_params"])


def recommendations(new, baseline):
    lines = []
    if baseline is None:
        lines.append("No completed experiment 08 run exists for this mode; no cross-architecture gain is claimed.")
    else:
        delta = new["val_miou"] - baseline["val_miou"]
        lines.append(f"Best validation mIoU changed by {delta * 100:+.2f} percentage points against matching mode 08.")
        lines.append("Retain the new configuration as a candidate and confirm with additional paired seeds."
                     if delta > 0 else "Retain experiment 08 as the current reference; do not replace it based on this trial.")
    if new["stop_reason"] == "early_stopping":
        lines.append("Stopped after 10 epochs without an improvement above 0.001 over the significant reference. Merely increasing max epochs is not the proposed fix.")
    lines.append("Inspect chair/sofa IoU, false foreground regions and object boundaries. If validation plateaus, try backbone LR 3e-5 as one separate experiment; if unstable, return to the initial R50-COCO configuration before another change.")
    lines.append("This transfer trial jointly changes backbone, semantic decoder, COCO pretraining, input normalization and backbone BN policy. It cannot isolate the decoder's effect.")
    return lines


def qualitative(models, ids, output):
    plt = _plt()
    fig, axes = plt.subplots(len(ids), 2 + len(models), figsize=(4 * (2 + len(models)), 3 * len(ids)), squeeze=False)
    with torch.no_grad():
        for row, image_id in enumerate(ids):
            with Image.open(VOC / "JPEGImages" / f"{image_id}.jpg") as source:
                image = source.convert("RGB")
            with Image.open(VOC / "SegmentationClass" / f"{image_id}.png") as source:
                target = remap_mask(np.array(source))
            panels = [("Original", np.asarray(image)), ("GT (magenta: ignored)", overlay(image, target))]
            for label, model, dataset in models:
                batch = native.collate_native([dataset([image_id])[0]])
                h, w = target.shape
                prediction = model(batch["images"])[0, :, :h, :w].argmax(0).numpy().astype(np.uint8)
                painted = overlay(image, prediction)
                panels.append((label, painted))
                if label.startswith("09"):
                    dest = output / "overlays"
                    dest.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(painted).save(dest / f"{image_id}_overlay.png")
                    Image.fromarray(prediction).save(dest / f"{image_id}_mask.png")
            for ax, (label, panel) in zip(axes[row], panels):
                ax.imshow(panel)
                ax.set_title(f"{label}\n{image_id}", fontsize=8)
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "qualitative_val.png", dpi=120)
    plt.close(fig)


def render(mode):
    configure("cpu", 42)
    splits, _, manifest = native.verify_prepared()
    hashes = protocol_hashes()
    run, baseline = read_run(ROOT, mode), read_run(PARENT, mode, optional=True)
    model, checkpoint_hash = load_run_model(run, mode, ROOT, manifest, build_model, hashes)
    from semantic_data import CocoDataset, color
    models = []
    baseline_hash = None
    if baseline is not None:
        validate_comparison_configs(baseline["config"], run["config"])
        old, baseline_hash = load_run_model(baseline, mode, PARENT, manifest, old_model,
                                            color_experiment.protocol_hashes())
        models.append(("08 R18 + jitter", old, color.ColorDataset))
    models.append(("09 R50 COCO Semantic FPN", model, CocoDataset))
    output = ROOT / "report" / mode
    output.mkdir(parents=True, exist_ok=True)
    new = summarize(run)
    previous = summarize(baseline) if baseline else None
    advice = recommendations(new, previous)
    json_write(output / "comparison.json", dict(mode=mode, seed=42, baseline=previous, semantic_fpn=new,
               delta_val_miou=new["val_miou"] - previous["val_miou"] if previous else None,
               source_hashes=hashes, split_hashes=manifest["split_hashes"],
               checkpoint_sha256=checkpoint_hash, baseline_checkpoint_sha256=baseline_hash,
               qualitative_ids=splits["val"][:8], test_evaluated=False, recommendations=advice))
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    versions = [("09 R50 COCO", run)]
    if baseline:
        versions.insert(0, ("08 R18 ImageNet", baseline))
    for label, item in versions:
        history = item["history"]
        x = [r["epoch"] for r in history]
        axes[0].plot(x, [r["val_miou"] for r in history], label=label + " val")
        axes[0].plot(x, [r["train_eval_miou"] for r in history], "--", alpha=.5, label=label + " train")
        axes[1].plot(x, [r["val_loss"] for r in history], label=label)
        axes[2].plot(x, [r["train_val_gap"] for r in history], label=label)
    for ax, title in zip(axes, ("mIoU", "Validation loss", "Train-validation gap")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=140)
    plt.close(fig)
    qualitative(models, splits["val"][:8], output)
    lines = [f"# Semantic FPN R50 COCO / {mode} / seed 42", "",
             "700 native train / 30 validation / 30 internal test; the frozen split and ColorJitter from 08 are reused. Test is not evaluated by this report.", "",
             "This is a transfer-learning adaptation of the semantic branch of Panoptic FPN (CVPR 2019), not a reproduction of the paper's benchmark or full panoptic task.", "",
             f"Best val mIoU: {new['val_miou'] * 100:.2f}%; epoch {new['best_epoch']}; trained {new['epochs']} epochs; stop: {new['stop_reason']}. Trainable parameters: {new['trainable_params']:,}.", "",
             "| Class | 08 IoU | 09 IoU |", "| --- | --- | --- |"]
    for index, name in enumerate(NAMES):
        old = f"{previous['val_iou'][index] * 100:.2f}%" if previous else "unavailable"
        lines.append(f"| {name} | {old} | {new['val_iou'][index] * 100:.2f}% |")
    lines += ["", "## Interpretation and next experiment", ""] + [f"- {line}" for line in advice]
    lines += ["", "One seed and 30 validation images are exploratory evidence. The source includes official VOC train+val; this is internal validation. A/B freezing comparisons must use the two modes of experiment 09.", "",
              "![Curves](learning_curves.png)", "", "![Predictions](qualitative_val.png)", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write_ab_summary()
    print(f"{mode}: best validation mIoU={new['val_miou']:.4f}; report: {output / 'REPORT.md'}", flush=True)


def write_ab_summary():
    runs = {mode: read_run(ROOT, mode, optional=True) for mode in MODES}
    if not all(runs.values()):
        return
    result = {mode: summarize(run) for mode, run in runs.items()}
    result["delta_full_minus_head_val_miou"] = result["full_finetune"]["val_miou"] - result["head_only"]["val_miou"]
    json_write(ROOT / "report/ab_comparison.json", dict(seed=42, validation=result, test_evaluated=False))


def final_test(modes):
    configure("cpu", 42)
    splits, rows, manifest = native.verify_prepared()
    hashes = protocol_hashes()
    # Validate all requested modes before evaluating any heldout examples.
    runs = {mode: read_run(ROOT, mode) for mode in modes}
    results = {}
    for mode, run in runs.items():
        checkpoint_hash = sha256(run["folder"] / "best.pt")
        provenance = dict(mode=mode, seed=42, split="test", image_count=len(splits["test"]),
                          checkpoint_sha256=checkpoint_hash, source_hashes=hashes,
                          split_hashes=manifest["split_hashes"], selected_by="validation_miou",
                          best_epoch=run["best"]["epoch"])
        output = ROOT / "test" / mode
        output.mkdir(parents=True, exist_ok=True)
        path = output / "metrics.json"
        verify_run_lock(ROOT, manifest, current_hashes=hashes)
        if path.exists():
            cached = json_read(path)
            if cached.get("provenance") != provenance:
                raise ValueError("Existing final test belongs to different checkpoints/configuration")
            results[mode] = cached["metrics"]
            print(f"{mode}: using existing final test result", flush=True)
            continue
        model, _ = load_run_model(run, mode, ROOT, manifest, build_model, hashes)
        metrics = evaluate_native(model, loader(splits["test"], rows, torch.Generator().manual_seed(42)),
                                  progress=True, description=f"Final TEST {mode}")
        if not metrics["valid"]:
            raise ValueError("Final seven-class test metric invalid")
        json_write(path, dict(provenance=provenance, metrics=metrics))
        results[mode] = metrics
        del model
    # Include previously evaluated modes when generating the aggregate, without inference.
    for mode in MODES:
        path = ROOT / "test" / mode / "metrics.json"
        if mode not in results and path.exists():
            results[mode] = json_read(path)["metrics"]
    lines = ["# Final internal test / Semantic FPN R50 COCO / seed 42", "",
             "Best checkpoints selected using validation only. No tuning is performed on test results.", "",
             "| Mode | Test mIoU | Test pixel accuracy | Test loss |", "| --- | --- | --- | --- |"]
    for mode, metrics in results.items():
        lines.append(f"| {mode} | {metrics['miou'] * 100:.2f}% | {metrics['pixel_accuracy'] * 100:.2f}% | {metrics['loss']:.4f} |")
        print(f"{mode}: TEST mIoU={metrics['miou']:.4f}", flush=True)
    lines += ["", "| Class | " + " | ".join(results) + " |", "| --- | " + " | ".join("---" for _ in results) + " |"]
    for index, name in enumerate(NAMES):
        lines.append("| " + name + " | " + " | ".join(f"{m['iou'][index] * 100:.2f}%" for m in results.values()) + " |")
    lines += ["", "Only 30 internal test images and one seed. Source includes official VOC train+val; not an official VOC validation benchmark.", ""]
    (ROOT / "test/REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return results
