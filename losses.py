"""Losses for the CFRP segmentation project.

Combined loss = w_ce * weighted CrossEntropy + w_ft * Focal-Tversky.

Rationale (see project notes): the rare "Other" class is a thin structure present
in ~90% of patches but only ~0.9% of pixels. Focal-Tversky handles this directly:
Tversky lets us weight false negatives (beta) harder than false positives (alpha)
so the model is pushed to *find* the rare class; the focal exponent (gamma)
concentrates learning on hard, low-overlap classes. It is macro-averaged over
classes, which aligns with the mean-IoU eval metric. The lightly-weighted CE term
keeps pixel-level gradients and pixel-accuracy healthy and stabilizes training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, gamma: float = 0.75,
                 num_classes: int = 4, eps: float = 1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.num_classes, self.eps = num_classes, eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B,C,H,W]; target: [B,H,W] int
        probs = torch.softmax(logits, dim=1)
        onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)  # aggregate over batch + spatial -> per-class scalars
        tp = (probs * onehot).sum(dims)
        fp = (probs * (1 - onehot)).sum(dims)
        fn = ((1 - probs) * onehot).sum(dims)

        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        focal_tversky = (1 - tversky).clamp(min=0) ** self.gamma
        return focal_tversky.mean()  # macro over classes


class CombinedLoss(nn.Module):
    def __init__(self, class_weights=None, w_ce: float = 0.5, w_ft: float = 1.0,
                 alpha: float = 0.3, beta: float = 0.7, gamma: float = 0.75,
                 num_classes: int = 4):
        super().__init__()
        if class_weights is not None and not torch.is_tensor(class_weights):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.ft = FocalTverskyLoss(alpha, beta, gamma, num_classes)
        self.w_ce, self.w_ft = w_ce, w_ft

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        ft = self.ft(logits, target)
        loss = self.w_ce * ce + self.w_ft * ft
        return loss, {"ce": ce.detach(), "ft": ft.detach()}
