"""Qualitative predictions: image | ground truth | prediction, side by side.

Loads the best checkpoint and renders a montage on held-out test patches
(train_img_3). Picks patches that contain the rare "Other" class so the hard
cases are actually shown, not just easy resin/fiber tiles.

Run:
  python visualize.py                       # 6 panels -> runs/.../predictions.png
  python visualize.py --n 8 --ckpt runs/resnet34_unet/best.pth
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from fiberdataset.fiber_dataset_utils import get_transformations
from models.build_model import build_model
from metrics import CLASS_NAMES
from train import IMAGENET_MEAN, IMAGENET_STD

# Consistent palette (RGB 0-1) for the 4 classes.
PALETTE = np.array([
    [0.95, 0.55, 0.10],   # 0 = 0deg Fiber  (orange)
    [0.12, 0.20, 0.55],   # 1 = Resin       (navy)
    [0.20, 0.65, 0.25],   # 2 = 90deg Fiber (green)
    [0.85, 0.12, 0.12],   # 3 = Other       (red)
])


def colorize(mask: np.ndarray) -> np.ndarray:
    return PALETTE[mask]


def pick_patches(lbl_dir: str, n: int) -> list[str]:
    """Choose n label patches, prioritizing those richest in the rare class 3."""
    paths = sorted(glob.glob(os.path.join(lbl_dir, "*.png")))
    scored = []
    for p in paths:
        a = np.array(Image.open(p))
        scored.append(((a == 3).mean(), p))
    scored.sort(reverse=True)
    half = n // 2
    hard = [p for _, p in scored[:half]]                  # most "Other"
    rest = [p for _, p in scored[half::max(1, len(scored) // max(1, n - half))]]
    chosen = (hard + rest)[:n]
    return chosen


def main():
    cfg = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(cfg.ckpt, map_location=device)
    model = build_model(encoder_name=ckpt.get("encoder", "resnet34"),
                        num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {cfg.ckpt} (epoch {ckpt.get('epoch')}, val mIoU {ckpt.get('val_mIoU'):.4f})")

    tf = get_transformations(IMAGENET_MEAN, IMAGENET_STD, "val")
    lbl_paths = pick_patches(cfg.test_lbl_dir, cfg.n)

    fig, axes = plt.subplots(cfg.n, 3, figsize=(9, 3 * cfg.n))
    if cfg.n == 1:
        axes = axes[None, :]
    for i, lp in enumerate(lbl_paths):
        ip = os.path.join(cfg.test_img_dir, os.path.basename(lp))
        img = np.array(Image.open(ip).convert("RGB"))
        gt = np.array(Image.open(lp))
        x = tf(image=img, mask=gt)["image"].unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            pred = model(x).argmax(1)[0].cpu().numpy()

        axes[i, 0].imshow(img); axes[i, 0].set_ylabel(os.path.basename(lp).replace(".png", ""), fontsize=7)
        axes[i, 1].imshow(colorize(gt))
        axes[i, 2].imshow(colorize(pred))
        for j in range(3):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        if i == 0:
            axes[0, 0].set_title("Input"); axes[0, 1].set_title("Ground truth"); axes[0, 2].set_title("Prediction")

    legend = [Patch(facecolor=PALETTE[k], label=CLASS_NAMES[k]) for k in range(len(CLASS_NAMES))]
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = cfg.out or os.path.join(os.path.dirname(cfg.ckpt), "predictions.png")
    fig.savefig(out, dpi=110)
    print(f"saved -> {out}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/resnet34_unet/best.pth")
    p.add_argument("--test-img-dir", default="patches/test/images")
    p.add_argument("--test-lbl-dir", default="patches/test/labels")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--out", default=None)
    return p.parse_args()


if __name__ == "__main__":
    main()
