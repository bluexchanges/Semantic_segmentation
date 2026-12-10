"""Compare validation results against frozen experiment 07, without test tuning."""
from color_data import ROOT, PARENT, VOC, native
from experiment import protocol_hashes
import numpy as np
from PIL import Image
import torch
from fpn_experiment.checkpoint import read_checkpoint
from fpn_experiment.data import remap_mask
from fpn_experiment.io import json_read, json_write, sha256
from fpn_experiment.model import build_model
from fpn_experiment.runtime import configure
from fpn_experiment.visuals import overlay, _plt, NAMES


def completed_run(root, mode):
    folder = root / "runs/seed_42" / mode
    status = json_read(folder / "status.json")
    if status["status"] != "completed":
        raise ValueError(f"{root.name}/{mode} must finish before reporting")
    history = json_read(folder / "history.json")
    best = next(row for row in history if row["epoch"] == status["best_epoch"])
    if abs(best["val_miou"] - status["best_val_miou"]) > 1e-12:
        raise ValueError("Best epoch/history/status disagree")
    return folder, status, history, best


def compare_results(mode, old, new):
    _, old_status, _, old_best = old
    _, status, _, best = new
    return dict(mode=mode, seed=42, baseline_val_miou=old_best["val_miou"],
                colorjitter_val_miou=best["val_miou"],
                delta_val_miou=best["val_miou"] - old_best["val_miou"],
                baseline_gap=old_best["train_val_gap"], colorjitter_gap=best["train_val_gap"],
                baseline_best_epoch=old_best["epoch"], best_epoch=best["epoch"],
                epochs=status["epoch"], stop_reason=status["stop_reason"],
                baseline_elapsed_seconds=old_status["elapsed_seconds"],
                elapsed_seconds=status["elapsed_seconds"],
                baseline_val_iou=old_best["val_iou"], val_iou=best["val_iou"])


def recommendations(result):
    delta = result["delta_val_miou"]
    gap_delta = result["colorjitter_gap"] - result["baseline_gap"]
    lines = []
    if delta > 0:
        lines.append("ColorJitter improved validation mIoU for this seed. Confirm the result with paired seeds 43/44 before treating it as a general gain.")
    else:
        lines.append("ColorJitter did not improve validation mIoU for this seed. Retain experiment 07 as the reference configuration.")
    lines.append(f"Train-validation gap changed by {gap_delta * 100:+.2f} percentage points; a smaller gap alone is insufficient if validation mIoU decreases.")
    if result["stop_reason"] == "early_stopping":
        lines.append("Training stopped because significant validation gains did not exceed 0.001 for 10 epochs. Raising the epoch limit alone is not the next experiment.")
    lines.append("Inspect chair/sofa IoU and the same validation overlays. Next, test capped class-weighted cross-entropy as a separate change; if unstable, restore the reference configuration before testing backbone LR 3e-5. Do not combine these changes in one trial.")
    return lines


def render(mode):
    configure("cpu", 42)
    splits, _, manifest = native.verify_prepared()
    hashes = protocol_hashes()
    lock = json_read(ROOT / "experiment.lock.json")
    if any(lock["source_hashes"].get(key) != value for key, value in hashes.items()):
        raise ValueError("Experiment 08 source changed after training")
    old, new = completed_run(PARENT, mode), completed_run(ROOT, mode)
    # Require a paired comparison; only the photometric treatment/protocol differs.
    old_cfg, new_cfg = (json_read(run[0] / "config.json") for run in (old, new))
    allowed = {"protocol", "augmentation", "color_jitter", "environment"}
    if {k: v for k, v in old_cfg.items() if k not in allowed} != {
            k: v for k, v in new_cfg.items() if k not in allowed}:
        raise ValueError("Unexpected configuration differences from experiment 07")
    result = compare_results(mode, old, new)
    output = ROOT / "report" / mode
    output.mkdir(parents=True, exist_ok=True)
    models = []
    checkpoint_hashes = {}
    for label, run in (("07 flip only", old), ("08 ColorJitter", new)):
        folder, status, _, _ = run
        path = folder / "best.pt"
        payload = read_checkpoint(path)
        if payload["epoch"] != status["best_epoch"]:
            raise ValueError("Checkpoint epoch differs from recorded best epoch")
        if payload["source_hashes"] != json_read(folder.parents[2] / "experiment.lock.json")["source_hashes"]:
            raise ValueError("Checkpoint source hashes differ from experiment lock")
        checkpoint_hashes[label] = sha256(path)
        model = build_model(mode=mode, seed=42, weights_path=native.WEIGHTS)
        model.load_state_dict(payload["model"], strict=True)
        models.append((label, model.eval()))
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for label, run in (("07 flip only", old), ("08 ColorJitter", new)):
        history = run[2]
        epochs = [r["epoch"] for r in history]
        axes[0].plot(epochs, [r["val_miou"] for r in history], label=label + " val")
        axes[0].plot(epochs, [r["train_eval_miou"] for r in history], "--", alpha=.6, label=label + " train")
        axes[1].plot(epochs, [r["val_loss"] for r in history], label=label)
        axes[2].plot(epochs, [r["train_val_gap"] for r in history], label=label)
    for ax, title in zip(axes, ("mIoU", "Validation loss", "Train-validation gap")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=140)
    plt.close(fig)
    ids = splits["val"][:8]  # Same IDs as the previous pilot's qualitative panel.
    fig, axes = plt.subplots(len(ids), 4, figsize=(16, 3 * len(ids)), squeeze=False)
    with torch.no_grad():
        for row, image_id in enumerate(ids):
            with Image.open(VOC / "JPEGImages" / f"{image_id}.jpg") as source:
                image = source.convert("RGB")
            with Image.open(VOC / "SegmentationClass" / f"{image_id}.png") as source:
                gt = remap_mask(np.array(source))
            batch = native.collate_native([native.NativeDataset([image_id])[0]])
            panels = [("Original", np.asarray(image)), ("Ground truth", overlay(image, gt))]
            for label, model in models:
                prediction = model(batch["images"])[0, :, :gt.shape[0], :gt.shape[1]].argmax(0).numpy().astype(np.uint8)
                painted = overlay(image, prediction)
                panels.append((label, painted))
                if label.startswith("08"):
                    dest = output / "overlays"
                    dest.mkdir(exist_ok=True)
                    Image.fromarray(painted).save(dest / f"{image_id}_overlay.png")
                    Image.fromarray(prediction).save(dest / f"{image_id}_mask.png")
            for ax, (label, panel) in zip(axes[row], panels):
                ax.imshow(panel)
                ax.set_title(f"{label}\n{image_id}", fontsize=8)
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "qualitative_val.png", dpi=120)
    plt.close(fig)
    advice = recommendations(result)
    json_write(output / "comparison.json", dict(
        comparison=result, source_hashes=hashes, checkpoint_hashes=checkpoint_hashes,
        split_hashes=manifest["split_hashes"], qualitative_ids=ids,
        scope="one paired seed, fixed 700/30/30 native split; ColorJitter only",
        test_evaluated=False, recommendations=advice))
    lines = [f"# Mild ColorJitter / {mode} / seed 42", "",
             "Same 700 native training photos and 30 validation photos as experiment 07. Internal test remains unused. The source includes official VOC train+val, so these are internal validation results.", "",
             "| Metric | 07 flip only | 08 ColorJitter |", "| --- | --- | --- |",
             f"| Best val mIoU | {result['baseline_val_miou'] * 100:.2f}% | {result['colorjitter_val_miou'] * 100:.2f}% |",
             f"| Train-val gap at best epoch | {result['baseline_gap']:.4f} | {result['colorjitter_gap']:.4f} |",
             f"| Best epoch | {result['baseline_best_epoch']} | {result['best_epoch']} |", "",
             f"Validation change: {result['delta_val_miou'] * 100:+.2f} percentage points. Stop: {result['stop_reason']} after {result['epochs']} epochs.", "",
             "Fresh ImageNet initialization; same FPN, optimizer, LR, batch order, masks and geometry. Only training RGB receives ColorJitter with probability 0.5: brightness/contrast factors 0.85-1.15 and saturation 0.90-1.10; hue unchanged. Validation and train-eval receive no augmentation.", "",
             "| Class | 07 IoU | 08 IoU | Delta (pp) |", "| --- | --- | --- | --- |"]
    for name, before, after in zip(NAMES, result["baseline_val_iou"], result["val_iou"]):
        lines.append(f"| {name} | {before * 100:.2f}% | {after * 100:.2f}% | {(after - before) * 100:+.2f} |")
    lines += ["", "## Interpretation and next experiment", ""]
    lines += [f"- {line}" for line in advice]
    lines += ["", "Only one seed and 30 validation images: results need confirmation. Additional A/B runs must apply the same treatment to both modes before comparing the treatment's effect across modes.", "",
              "![Curves](learning_curves.png)", "", "![Validation overlays](qualitative_val.png)", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Validation: {result['baseline_val_miou']:.4f} -> {result['colorjitter_val_miou']:.4f} ({result['delta_val_miou'] * 100:+.2f} pp)")
    print(f"Report: {output / 'REPORT.md'}")
    return result
