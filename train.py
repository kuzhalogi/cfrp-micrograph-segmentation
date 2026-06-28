"""Train a ResNet34-UNet for CFRP micrograph semantic segmentation.

Pipeline (all fixes from the audit folded in):
  - ImageNet normalization (the pretrained encoder expects it), augmentation on
    TRAIN only (validation/test are clean -> honest metrics).
  - Train/val from train_img_1 + train_img_2 patches (80/20). Held-out test =
    train_img_3 patches (never trained on) -> real generalization number.
  - Loss = weighted CE + Focal-Tversky (handles the rare thin "Other" class).
  - Metrics = per-class IoU, mean IoU, pixel accuracy (confusion-matrix based).
  - AMP mixed precision (6 GB GPU), best checkpoint by val mIoU, CSV + PNG curves.

Run:
  python train.py                 # uses defaults below
  python train.py --epochs 50 --batch-size 4 --lr 3e-4
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from fiberdataset.FiberDataset import FiberDataset
from fiberdataset.fiber_dataset_utils import get_transformations
from models.build_model import build_model
from losses import CombinedLoss
from metrics import SegmentationMetrics, CLASS_NAMES

# ImageNet preprocessing the pretrained encoder was trained with.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Mild inverse-sqrt-frequency CE weights for [0deg, resin, 90deg, other].
CE_WEIGHTS = [1.0, 0.45, 0.5, 3.0]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(cfg):
    """Train/val loaders (img1+img2, augmented train / clean val) + clean test loader."""
    train_tf = get_transformations(IMAGENET_MEAN, IMAGENET_STD, "train")
    eval_tf = get_transformations(IMAGENET_MEAN, IMAGENET_STD, "val")

    # Two views over the same train directory: one augmented, one clean. Splitting
    # by index keeps val free of augmentation (the audit bug) while staying aligned.
    train_full = FiberDataset(cfg.train_img_dir, cfg.train_lbl_dir, transform=train_tf)
    val_full = FiberDataset(cfg.train_img_dir, cfg.train_lbl_dir, transform=eval_tf)
    n = len(train_full)
    train_idx, val_idx = train_test_split(np.arange(n), test_size=0.2, random_state=cfg.seed)

    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(val_full, val_idx)
    test_ds = FiberDataset(cfg.test_img_dir, cfg.test_lbl_dir, transform=eval_tf)

    common = dict(num_workers=cfg.num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              drop_last=True, **common)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, **common)
    print(f"patches -> train {len(train_ds)} | val {len(val_ds)} | test(held-out img3) {len(test_ds)}")
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    metrics = SegmentationMetrics(num_classes, device=device)
    total_loss = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(imgs)
            loss, _ = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        metrics.update(logits.float(), labels)
    res = metrics.compute()
    res["loss"] = total_loss / len(loader.dataset)
    return res


def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"device={device} | out_dir={cfg.out_dir}")

    train_loader, val_loader, test_loader = build_loaders(cfg)

    model = build_model(encoder_name=cfg.encoder, num_classes=cfg.num_classes).to(device)
    if cfg.loss == "ce":
        # Plain weighted cross-entropy baseline (ablation: shows the Focal-Tversky
        # contribution, esp. on the rare "Other" class). w_ce=1, w_ft=0.
        criterion = CombinedLoss(class_weights=CE_WEIGHTS, w_ce=1.0, w_ft=0.0,
                                 num_classes=cfg.num_classes).to(device)
    else:
        criterion = CombinedLoss(class_weights=CE_WEIGHTS, w_ce=cfg.w_ce, w_ft=cfg.w_ft,
                                 num_classes=cfg.num_classes).to(device)
    print(f"loss={cfg.loss}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    csv_path = os.path.join(cfg.out_dir, "metrics.csv")
    history = []
    best_miou, best_path = -1.0, os.path.join(cfg.out_dir, "best.pth")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(imgs)
                loss, _ = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * imgs.size(0)
        scheduler.step()
        train_loss = run_loss / len(train_loader.dataset)

        val = evaluate(model, val_loader, criterion, device, cfg.num_classes)
        dt = time.time() - t0
        print(f"[{epoch:03d}/{cfg.epochs}] {dt:5.1f}s lr={scheduler.get_last_lr()[0]:.2e} "
              f"train_loss={train_loss:.4f} | val_loss={val['loss']:.4f} "
              f"val_mIoU={val['mean_iou']:.4f} val_pixAcc={val['pixel_acc']:.4f}")

        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
               "val_mIoU": val["mean_iou"], "val_pixAcc": val["pixel_acc"]}
        for name in CLASS_NAMES:
            row[f"val_IoU_{name}"] = val["per_class_iou"][name]
        history.append(row)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader(); w.writerows(history)

        if val["mean_iou"] > best_miou:
            best_miou = val["mean_iou"]
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_mIoU": best_miou, "encoder": cfg.encoder,
                        "class_names": CLASS_NAMES}, best_path)
            print(f"        saved new best (val mIoU={best_miou:.4f}) -> {best_path}")

    plot_curves(history, os.path.join(cfg.out_dir, "curves.png"))

    # Final: held-out test (train_img_3) with the best checkpoint.
    print("\n=== Held-out test (train_img_3, unseen) with best checkpoint ===")
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    test = evaluate(model, test_loader, criterion, device, cfg.num_classes)
    print(f"TEST  mIoU={test['mean_iou']:.4f}  pixAcc={test['pixel_acc']:.4f}  "
          f"mAcc={test['mean_acc']:.4f}")
    for name in CLASS_NAMES:
        print(f"  {name:<12} IoU={test['per_class_iou'][name]:.4f}  "
              f"recall={test['per_class_recall'][name]:.4f}")
    with open(os.path.join(cfg.out_dir, "test_metrics.txt"), "w") as f:
        f.write(f"best_epoch_val_mIoU={best_miou:.4f}\n")
        f.write(f"test_mIoU={test['mean_iou']:.4f}\ntest_pixAcc={test['pixel_acc']:.4f}\n")
        for name in CLASS_NAMES:
            f.write(f"test_IoU_{name}={test['per_class_iou'][name]:.4f}\n")
    print("Done.")


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["val_mIoU"] for h in history], color="tab:green")
    ax[1].set_title("Val mean IoU"); ax[1].set_xlabel("epoch")
    for name in CLASS_NAMES:
        ax[2].plot(ep, [h[f"val_IoU_{name}"] for h in history], label=name)
    ax[2].set_title("Val per-class IoU"); ax[2].set_xlabel("epoch"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110)
    print(f"saved curves -> {path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-img-dir", default="patches/train/images")
    p.add_argument("--train-lbl-dir", default="patches/train/labels")
    p.add_argument("--test-img-dir", default="patches/test/images")
    p.add_argument("--test-lbl-dir", default="patches/test/labels")
    p.add_argument("--out-dir", default="runs/resnet34_unet")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--loss", choices=["combined", "ce"], default="combined",
                   help="'combined' = weighted CE + Focal-Tversky (default); "
                        "'ce' = weighted cross-entropy only (ablation baseline)")
    p.add_argument("--num-classes", type=int, default=4)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--w-ce", type=float, default=0.5)
    p.add_argument("--w-ft", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    main()
