import torch
from .numerics import resize_bilinear, cross_entropy_sum as _ce_sum


def restore_logits(logits, *, size):
    if logits.ndim != 3 or logits.shape[0] != 7:
        raise ValueError("Expected logits 7xHxW")
    return resize_bilinear(logits.unsqueeze(0), size)[0]


def cross_entropy_sum(logits, target):
    valid = int((target != 255).sum().item())
    if valid == 0:
        return logits.sum() * 0, 0
    loss = _ce_sum(logits.unsqueeze(0), target.unsqueeze(0).long())
    return loss, valid


class SegmentationMetrics:
    def __init__(self, num_classes=7, ignore_index=255):
        self.classes, self.ignore = num_classes, ignore_index
        self.confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError("Prediction/GT shapes differ")
        target, prediction = target.detach().cpu().long(), prediction.detach().cpu().long()
        keep = target != self.ignore
        target, prediction = target[keep], prediction[keep]
        if target.numel() == 0:
            return
        if ((target < 0) | (target >= self.classes) |
            (prediction < 0) | (prediction >= self.classes)).any().item():
            raise ValueError("Class ID out of range")
        indices = target.reshape(-1) * self.classes + prediction.reshape(-1)
        self.confusion += torch.bincount(indices, minlength=self.classes ** 2).reshape(
            self.classes, self.classes)

    def compute(self):
        cm = self.confusion.double()
        tp = cm.diag()
        unions = cm.sum(0) + cm.sum(1) - tp
        iou = [float(t / u) if u > 0 else None for t, u in zip(tp, unions)]
        valid = all(v is not None for v in iou)
        total = cm.sum().item()
        return dict(iou=iou, miou=sum(iou) / self.classes if valid else None,
                    pixel_accuracy=float(tp.sum() / total) if total else None, valid=valid)
