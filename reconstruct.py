"""Full-micrograph segmentation by tiling, predicting, and stitching.

The model operates on 512x512 tiles, but real micrographs are large panoramas.
This script slides a 512 window over a whole image, predicts each tile, and
reassembles a full-resolution segmentation map -- which is what makes the model
useful for sample-level analysis (fiber volume ratio, crack search, ...).

If a ground-truth label image is given, full-image mIoU / pixel accuracy are also
reported (the honest whole-image number, complementing the per-patch test eval).

Run:
  python reconstruct.py --image inputs/eval/train_img_3.jpg \
                        --gt targets/test/GTC_3.tif \
                        --ckpt runs/resnet34_unet/best.pth
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import cv2
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from fiberdataset.fiber_dataset_utils import get_transformations
from models.build_model import build_model
from metrics import SegmentationMetrics, CLASS_NAMES
from train import IMAGENET_MEAN, IMAGENET_STD
from visualize import PALETTE, colorize

Image.MAX_IMAGE_PIXELS = None  # these micrographs are ~90 MP

PATCH = 512

# Ground-truth .tif colours (as read by cv2, i.e. BGR) -> class index.
GT_BGR2IDX = {
    (255, 255, 255): 0,  # 0deg Fiber
    (0, 0, 255): 1,      # Resin
    (255, 0, 0): 2,      # 90deg Fiber
    (0, 255, 0): 3,      # Other
}


def tile_origins(size: int, patch: int = PATCH) -> list[int]:
    """Edge-anchored tile starts covering [0, size) fully with full-size tiles."""
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, patch))
    if starts[-1] != size - patch:
        starts.append(size - patch)  # final tile flush with the edge
    return starts


def gt_to_index(gt_bgr: np.ndarray) -> np.ndarray:
    idx = np.zeros(gt_bgr.shape[:2], dtype=np.uint8)
    for color, c in GT_BGR2IDX.items():
        idx[np.all(gt_bgr == np.array(color), axis=-1)] = c
    return idx


@torch.no_grad()
def predict_full(model, image_rgb: np.ndarray, transform, device, batch: int = 8) -> np.ndarray:
    H, W = image_rgb.shape[:2]
    pred = np.zeros((H, W), dtype=np.uint8)
    coords = [(y, x) for y in tile_origins(H) for x in tile_origins(W)]

    buf_t, buf_yx = [], []

    def flush():
        if not buf_t:
            return
        x = torch.stack(buf_t).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x).argmax(1).cpu().numpy().astype(np.uint8)
        for (yy, xx), p in zip(buf_yx, out):
            pred[yy:yy + PATCH, xx:xx + PATCH] = p
        buf_t.clear(); buf_yx.clear()

    for i, (y, x) in enumerate(coords):
        tile = image_rgb[y:y + PATCH, x:x + PATCH]
        buf_t.append(transform(image=tile)["image"])
        buf_yx.append((y, x))
        if len(buf_t) == batch:
            flush()
        if (i + 1) % 80 == 0 or i + 1 == len(coords):
            print(f"  tiles {i+1}/{len(coords)}")
    flush()
    return pred


def main():
    cfg = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(cfg.ckpt, map_location=device)
    model = build_model(encoder_name=ckpt.get("encoder", "resnet34"),
                        num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(ckpt["model"]); model.eval()
    print(f"loaded {cfg.ckpt} (epoch {ckpt.get('epoch')}, val mIoU {ckpt.get('val_mIoU'):.4f})")

    image_rgb = np.array(Image.open(cfg.image).convert("RGB"))
    print(f"image {os.path.basename(cfg.image)} -> {image_rgb.shape[1]}x{image_rgb.shape[0]} (WxH)")
    transform = get_transformations(IMAGENET_MEAN, IMAGENET_STD, "val")
    pred = predict_full(model, image_rgb, transform, device, batch=cfg.batch_size)

    base = os.path.splitext(os.path.basename(cfg.image))[0]
    out_dir = cfg.out_dir; os.makedirs(out_dir, exist_ok=True)

    # full-resolution colorized prediction
    pred_png = os.path.join(out_dir, f"{base}_pred.png")
    Image.fromarray((colorize(pred) * 255).astype(np.uint8)).save(pred_png)
    print(f"saved full prediction -> {pred_png}")

    gt_idx = None
    if cfg.gt:
        gt_bgr = cv2.imread(cfg.gt)
        gt_idx = gt_to_index(gt_bgr)
        m = SegmentationMetrics(len(CLASS_NAMES), device=device)
        m.update(torch.from_numpy(pred.astype(np.int64)), torch.from_numpy(gt_idx.astype(np.int64)))
        res = m.compute()
        print(f"\nFULL-IMAGE  mIoU={res['mean_iou']:.4f}  pixAcc={res['pixel_acc']:.4f}")
        for n in CLASS_NAMES:
            print(f"  {n:<12} IoU={res['per_class_iou'][n]:.4f}")
        with open(os.path.join(out_dir, f"{base}_metrics.txt"), "w") as f:
            f.write(f"full_image_mIoU={res['mean_iou']:.4f}\nfull_image_pixAcc={res['pixel_acc']:.4f}\n")

    # downscaled comparison figure (stacked, since images are very wide)
    rows = 3 if gt_idx is not None else 2
    fig, ax = plt.subplots(rows, 1, figsize=(16, 3.2 * rows))
    ax[0].imshow(image_rgb); ax[0].set_title("Input micrograph")
    if gt_idx is not None:
        ax[1].imshow(colorize(gt_idx)); ax[1].set_title("Ground truth")
        ax[2].imshow(colorize(pred)); ax[2].set_title("Prediction")
    else:
        ax[1].imshow(colorize(pred)); ax[1].set_title("Prediction")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    legend = [Patch(facecolor=PALETTE[k], label=CLASS_NAMES[k]) for k in range(len(CLASS_NAMES))]
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    cmp_png = os.path.join(out_dir, f"{base}_comparison.png")
    fig.savefig(cmp_png, dpi=130)
    print(f"saved comparison -> {cmp_png}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="inputs/eval/train_img_3.jpg")
    p.add_argument("--gt", default="targets/test/GTC_3.tif",
                   help="optional ground-truth .tif for full-image metrics")
    p.add_argument("--ckpt", default="runs/resnet34_unet/best.pth")
    p.add_argument("--out-dir", default="runs/resnet34_unet")
    p.add_argument("--batch-size", type=int, default=8)
    return p.parse_args()


if __name__ == "__main__":
    main()
