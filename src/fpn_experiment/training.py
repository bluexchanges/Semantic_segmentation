import math
import torch
from .metrics import SegmentationMetrics, cross_entropy_sum, restore_logits
from .numerics import cross_entropy_sum as batch_cross_entropy_sum


def build_optimizer(model, config):
    groups = [dict(params=list(model.head.parameters()), lr=config["head_lr"])]
    if config["mode"] == "full_finetune":
        groups.append(dict(params=list(model.backbone.parameters()), lr=config["backbone_lr"]))
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"],
                             betas=tuple(config["betas"]), eps=config["eps"])


def build_scheduler(optimizer, config):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["max_epochs"], eta_min=config["eta_min"])


def _finite(tensors, kind):
    tensors = list(tensors)
    if tensors and not torch.stack([torch.isfinite(x).all() for x in tensors]).all().item():
        raise FloatingPointError(f"Nonfinite {kind}; baseline run must stop")


def _progress(batches, enabled, description):
    if not enabled:
        return batches
    from tqdm import tqdm
    return tqdm(batches, desc=description, unit="batch", leave=False)


def train_epoch(model, batches, *, optimizer, device, progress=False, description="Train"):
    model.train()
    total_loss, total_pixels, fallbacks = 0.0, 0, 0
    iterator = _progress(batches, progress, description)
    for batch in iterator:
        images = batch["images"].to(device=device, dtype=torch.float32)
        target = batch["targets"].to(device=device, dtype=torch.long)
        count = int((target != 255).sum().item())
        if count == 0:
            raise ValueError("All-void batch must be corrected by the data pipeline")
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss_sum = batch_cross_entropy_sum(logits, target)
        loss = loss_sum / count
        _finite([loss], "loss")
        loss.backward()
        _finite((p.grad for p in model.parameters() if p.grad is not None), "gradient")
        optimizer.step()
        _finite((p for p in model.parameters()), "parameter")
        total_loss += float(loss_sum.detach().item())
        total_pixels += count
        fallbacks += int(batch.get("fallbacks", 0))
        if progress:
            iterator.set_postfix(loss=f"{total_loss / total_pixels:.4f}")
    if not total_pixels:
        raise ValueError("Empty training dataset")
    return dict(loss=total_loss / total_pixels, valid_pixels=total_pixels, fallbacks=fallbacks)


@torch.no_grad()
def evaluate(model, batches, *, device, progress=False, description="Evaluate"):
    model.eval()
    meter = SegmentationMetrics()
    total_loss, total_pixels = 0.0, 0
    for batch in _progress(batches, progress, description):
        logits = model(batch["images"].to(device=device, dtype=torch.float32))
        for lowres, target in zip(logits, batch["targets"]):
            target = target.to(device=device, dtype=torch.long)
            native = restore_logits(lowres, size=target.shape)
            _finite([native], "evaluation logits")
            loss, count = cross_entropy_sum(native, target)
            total_loss += float(loss.item())
            total_pixels += count
            meter.update(native.argmax(0), target)
    result = meter.compute()
    if not math.isfinite(total_loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    return {**result, "loss": total_loss / total_pixels if total_pixels else None,
            "valid_pixels": total_pixels}
