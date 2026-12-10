from pathlib import Path
import numpy as np
from PIL import Image

NAMES = ["Background", "Bottle", "Chair", "Dining table", "Potted plant", "Sofa", "TV/Monitor"]
COLORS = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75],
                   [255, 225, 25], [0, 130, 200], [245, 130, 48],
                   [145, 30, 180]], dtype=np.uint8)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def overlay(image, mask):
    image = np.array(image.convert("RGB"), dtype=np.uint8)
    result = image.copy()
    for c in range(1, 7):
        selected = mask == c
        result[selected] = (0.45 * image[selected] + 0.55 * COLORS[c]).astype(np.uint8)
    result[mask == 255] = [255, 0, 255]
    return result


def preview_data(voc, ids, destination):
    from .data import remap_mask
    plt = _plt()
    figure, axes = plt.subplots(len(ids), 2, figsize=(9, 3 * len(ids)), squeeze=False)
    for row, image_id in enumerate(ids):
        with Image.open(Path(voc) / "JPEGImages" / f"{image_id}.jpg") as source:
            image = source.convert("RGB")
        with Image.open(Path(voc) / "SegmentationClass" / f"{image_id}.png") as source:
            mask = remap_mask(np.array(source))
        axes[row, 0].imshow(image)
        axes[row, 1].imshow(overlay(image, mask))
        axes[row, 0].set_title(image_id)
        axes[row, 1].set_title("Ground truth (magenta = void)")
    for ax in axes.flat:
        ax.axis("off")
    figure.tight_layout()
    figure.savefig(destination, dpi=100)
    plt.close(figure)


def plot_histories(histories, destination):
    plt = _plt()
    figure, axes = plt.subplots(3, 3, figsize=(17, 12), squeeze=False)
    for row, seed in enumerate((42, 43, 44)):
        for mode, style in (("head_only", "-"), ("full_finetune", "--")):
            items = histories.get((mode, seed), [])
            if not items:
                continue
            epochs = [r["epoch"] for r in items]
            for key, color in (("train_aug_loss", "gray"), ("train_eval_loss", "green"),
                               ("val_loss", "orange")):
                axes[row, 0].plot(epochs, [r[key] for r in items], style,
                                  label=f"{mode}: {key}", color=color)
            for key, color in (("train_eval_miou", "green"), ("val_miou", "orange")):
                axes[row, 1].plot(epochs, [r[key] for r in items], style,
                                  label=f"{mode}: {key}", color=color)
            axes[row, 2].plot(epochs, [r["train_val_gap"] for r in items], style, label=mode)
        for col, title in enumerate(("Loss", "mIoU", "Train - validation mIoU")):
            axes[row, col].set_title(f"Seed {seed}: {title}")
            axes[row, col].set_xlabel("Epoch")
            if axes[row, col].lines:
                axes[row, col].legend(fontsize=6)
            axes[row, col].grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def qualitative(voc, ids, *, models, device, seed, destination):
    import torch
    from tqdm import tqdm
    from .data import remap_mask
    from .metrics import restore_logits
    from .transforms import eval_transform
    examples = []
    with torch.no_grad():
        for image_id in tqdm(ids, desc="Rank qualitative examples", unit="image"):
            with Image.open(Path(voc) / "JPEGImages" / f"{image_id}.jpg") as source:
                image = source.convert("RGB")
            with Image.open(Path(voc) / "SegmentationClass" / f"{image_id}.png") as source:
                gt = remap_mask(np.array(source))
            item = eval_transform(image, Image.fromarray(gt), image_id=image_id)
            predictions, scores = {}, []
            for mode, model in models.items():
                lowres = model(item["image"].unsqueeze(0).to(device))[0]
                pred = restore_logits(lowres, size=gt.shape).argmax(0).cpu().numpy().astype(np.uint8)
                predictions[mode] = pred
                valid = gt != 255
                cm = np.bincount((gt[valid].astype(np.int64) * 7 + pred[valid]).ravel(),
                                 minlength=49).reshape(7, 7)
                tp = np.diag(cm)
                union = cm.sum(0) + cm.sum(1) - tp
                active = union[1:] > 0
                scores.append(float((tp[1:][active] / union[1:][active]).mean()) if active.any() else 0.0)
            examples.append(dict(image_id=image_id, image=image, gt=gt,
                                 predictions=predictions, score=sum(scores) / len(scores)))
    examples.sort(key=lambda r: (r["score"], r["image_id"]))
    chosen = [(r, "low") for r in examples[:4]] + [(r, "high") for r in examples[-4:]]
    plt = _plt()
    figure, axes = plt.subplots(len(chosen), 4, figsize=(16, 3 * len(chosen)), squeeze=False)
    selection = []
    for index, (item, group) in enumerate(chosen):
        image, gt, predictions = item["image"], item["gt"], item["predictions"]
        panels = [np.asarray(image), overlay(image, gt),
                  overlay(image, predictions["head_only"]), overlay(image, predictions["full_finetune"])]
        for col, (panel, title) in enumerate(zip(panels, ("Original", "Ground truth", "Head only", "Full fine-tune"))):
            axes[index, col].imshow(panel)
            axes[index, col].axis("off")
            axes[index, col].set_title(f"{title}: {item['image_id']} ({group})", fontsize=8)
        selection.append(dict(image_id=item["image_id"], score=item["score"],
                              selection=group, seed=seed))
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)
    return selection
