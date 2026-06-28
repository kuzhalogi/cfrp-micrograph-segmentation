"""Semantic-segmentation metrics for the CFRP project.

Everything is derived from an accumulated confusion matrix so that metrics are
computed over the *entire* dataset, not averaged per batch. Per-batch averaging
silently mishandles classes that are absent from a batch (e.g. the rare "Other"
class), which is exactly the failure mode we need to avoid here.

Class index mapping (see project notes):
    0 = 0 deg Fiber, 1 = Resin, 2 = 90 deg Fiber, 3 = Other

Metric definitions (standard, matching the brief's hidden eval):
    per-class IoU   = TP / (TP + FP + FN)
    mean IoU (mIoU) = unweighted mean of per-class IoU  (macro)
    pixel accuracy  = sum(TP) / total pixels
"""

from __future__ import annotations

import torch

CLASS_NAMES = ["0deg_Fiber", "Resin", "90deg_Fiber", "Other"]


class SegmentationMetrics:
    """Accumulates a confusion matrix and computes IoU / accuracy from it.

    Usage:
        m = SegmentationMetrics(num_classes=4, device=device)
        for ... in loader:
            m.update(preds, targets)        # preds/targets: [B,H,W] int labels
        results = m.compute()               # dict of metrics
    """

    def __init__(self, num_classes: int = 4, device: str | torch.device = "cpu"):
        self.num_classes = num_classes
        self.device = device
        self.reset()

    def reset(self) -> None:
        # confusion[t, p] = #pixels with true class t predicted as p
        self.confusion = torch.zeros(
            self.num_classes, self.num_classes, dtype=torch.int64, device=self.device
        )

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Add a batch.

        preds:   [B,H,W] or [B,C,H,W] (logits/probs -> argmax taken) integer/float
        targets: [B,H,W] integer class labels
        """
        if preds.dim() == 4:  # logits/probs -> hard predictions
            preds = preds.argmax(dim=1)
        preds = preds.reshape(-1).to(self.device, dtype=torch.int64)
        targets = targets.reshape(-1).to(self.device, dtype=torch.int64)

        k = (targets >= 0) & (targets < self.num_classes)  # guard against bad labels
        idx = self.num_classes * targets[k] + preds[k]
        binc = torch.bincount(idx, minlength=self.num_classes**2)
        self.confusion += binc.reshape(self.num_classes, self.num_classes)

    @torch.no_grad()
    def compute(self) -> dict:
        conf = self.confusion.double()
        tp = conf.diag()
        fp = conf.sum(dim=0) - tp          # predicted as c but truly other
        fn = conf.sum(dim=1) - tp          # truly c but predicted other
        support = conf.sum(dim=1)          # true pixels per class

        denom = tp + fp + fn
        # IoU is undefined for a class with no true and no predicted pixels -> NaN,
        # so it can be excluded from the mean rather than counted as 0.
        iou = torch.where(denom > 0, tp / denom, torch.full_like(tp, float("nan")))

        # per-class recall (a.k.a. per-class pixel accuracy)
        recall = torch.where(support > 0, tp / support, torch.full_like(tp, float("nan")))

        valid = ~torch.isnan(iou)
        mean_iou = iou[valid].mean() if valid.any() else torch.tensor(float("nan"))
        pixel_acc = tp.sum() / conf.sum().clamp(min=1)
        mean_acc = recall[~torch.isnan(recall)].mean()

        return {
            "mean_iou": float(mean_iou),
            "pixel_acc": float(pixel_acc),
            "mean_acc": float(mean_acc),
            "per_class_iou": {CLASS_NAMES[i]: float(iou[i]) for i in range(self.num_classes)},
            "per_class_recall": {CLASS_NAMES[i]: float(recall[i]) for i in range(self.num_classes)},
        }

    def __repr__(self) -> str:
        r = self.compute()
        lines = [f"mIoU={r['mean_iou']:.4f}  pixAcc={r['pixel_acc']:.4f}  mAcc={r['mean_acc']:.4f}"]
        for name in CLASS_NAMES:
            lines.append(f"  {name:<12} IoU={r['per_class_iou'][name]:.4f}  recall={r['per_class_recall'][name]:.4f}")
        return "\n".join(lines)
