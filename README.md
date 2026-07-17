# Semantic Segmentation of CFRP Micrographs

Pixel-wise semantic segmentation of carbon-fiber-reinforced-polymer (CFRP)
cross-section micrographs into four material phases. A U-Net with an
ImageNet-pretrained **ResNet-34** encoder is trained on two annotated micrographs
and evaluated on a **completely unseen third micrograph** — a genuine
generalization test.

> Reimplemented from a TensorFlow reference into PyTorch.

## Highlights

- **0.78 mean IoU / 0.93 pixel accuracy** on a micrograph never seen during training.
- **Rare-class focus** — the "Other" phase (voids/defects) is only ~0.9% of pixels
  yet appears in ~90% of patches; a class-weighted CE + Focal-Tversky loss reaches
  **0.59 IoU** on it.
- **Transfer learning on a tiny dataset** (2 source images / 549 patches) via an
  ImageNet-pretrained ResNet-34 encoder.
- **Whole-micrograph reconstruction** — per-tile predictions stitched back into the
  full image with **no tiling artifacts** (mIoU 0.785).
- **Tested metrics** — confusion-matrix IoU / pixel-accuracy unit-tested against
  hand-computed cases.

## Pipeline

```
full micrograph ─► 512×512 tiles ─► ResNet34-UNet ─► per-tile logits ─► stitch ─► full segmentation map
                   (patches-          (train.py)                         (reconstruct.py)
                    extraction)
```

## Data

**The micrograph images and dataset are not included in this repository.** The
CFRP micrographs and their annotations are covered by restricted academic/course
terms and are not redistributed here. This repository contains only the code
(model, training, evaluation, and reconstruction pipeline).

To run the pipeline you must supply your own micrographs and label maps and place
them under `inputs/`, `targets/`, and `patches/` (all git-ignored) following the
layout referenced in the Usage section. If you have legitimate access to the
original dataset, obtain it directly from its owner/course; it will not be
provided through this repo.

## Results (held-out test image `train_img_3`, never seen during training)

| Metric | Value |
|---|---|
| **Mean IoU** | **0.779** |
| **Pixel accuracy** | **0.926** |
| Mean class accuracy | 0.879 |

| Class | IoU | Recall | Pixel share |
|---|---|---|---|
| 0° Fiber (dots) | 0.770 | 0.976 | 10.2% |
| Resin (matrix) | 0.859 | 0.872 | 50.7% |
| 90° Fiber (stripes) | 0.903 | 0.988 | 38.2% |
| **Other** (voids/defects) | **0.585** | 0.680 | **0.9%** |

The "Other" class covers only ~0.9% of pixels yet appears as thin slivers in
~90% of patches — a hard, heavily-imbalanced target. Reaching **0.59 IoU** on an
unseen image is the main result. A 3-seed loss ablation (only the loss changed)
showed the Focal-Tversky term adds just +0.010 IoU on "Other" with a ±0.010 spread —
within noise on the very class it targets — so the rare-class result is driven mainly
by the pretrained encoder and class weighting, not the Tversky loss.

Stitching the per-tile predictions back into the **whole micrograph** gives
mIoU **0.785** / pixel accuracy **0.928**, matching the per-patch numbers, which
confirms there are no tiling artifacts.

> Qualitative figures (whole-micrograph reconstruction, sample predictions, and
> training curves) are produced locally under `runs/<name>/` at train time. They
> are not committed here because they render the source micrographs, which are not
> redistributed (see **Data**).

## Approach

**Architecture.** U-Net decoder on an ImageNet-pretrained ResNet-34 encoder
(`segmentation-models-pytorch`), 24.4M params. Transfer learning is used because
the dataset is tiny (2 source images / 549 patches) — a pretrained encoder
converges far faster and generalizes better than training from scratch. Inputs
are normalized with ImageNet statistics so the encoder sees its native
distribution. I/O is `[B,3,512,512] → [B,4,512,512]` logits.

**Loss `0.5·CE + 1.0·Focal-Tversky`.** Class balance analysis showed "Other"
is rare *in area* but *ubiquitous as thin structures*, so the lever is the loss,
not resampling. Focal-Tversky (α=0.3, β=0.7, γ=0.75) penalizes false negatives
(β>α) to push recall on the rare class and is macro-averaged over classes to
mirror mean-IoU; the lightly class-weighted cross-entropy keeps pixel accuracy
and gradients stable.

**Metrics.** Per-class IoU, mean IoU, and pixel accuracy are computed from an
accumulated confusion matrix over the whole evaluation set (not averaged
per-batch), which correctly handles classes absent from a given batch. See
`metrics.py` (unit-tested against hand-computed cases).

**Data split.** Patches are non-overlapping 512×512 tiles. `train_img_1` +
`train_img_2` → train/val (80/20); `train_img_3` is held out entirely as the test
set, so reported numbers reflect generalization to an unseen micrograph.

### Class index mapping
Labels are single-channel index maps `0–3` (determined by inspecting the data;
note `1`/`2` differ from the brief's listed order):

`0 = 0° Fiber · 1 = Resin · 2 = 90° Fiber · 3 = Other`

## Repository layout

```
models/build_model.py      ResNet34-UNet factory (smp)
models/unet.py             from-scratch U-Net (baseline reference)
fiberdataset/              Dataset + albumentations transforms
losses.py                  Focal-Tversky + combined loss
metrics.py                 confusion-matrix IoU / pixel-accuracy (tested)
train.py                   training: AMP, best-checkpoint, CSV + curves, held-out test
visualize.py               input | GT | prediction montage (on patches)
reconstruct.py             tile + stitch a full micrograph into one segmentation map
patches-extraction.ipynb   tiles full micrographs into 512x512 patches
runs/<name>/               checkpoints, metrics.csv, curves.png, predictions.png
```

## Setup

```bash
conda create -n cfrp-seg python=3.11 -y && conda activate cfrp-seg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Usage

```bash
# 1) extract 512x512 patches  -> run patches-extraction.ipynb (or adapt it)
# 2) train (writes runs/resnet34_unet/)
python train.py --epochs 40 --batch-size 8

# 3) qualitative predictions on held-out test patches
python visualize.py --n 6

# 4) segment a whole micrograph (full-image metrics if a GT .tif is given)
python reconstruct.py --image inputs/eval/train_img_3.jpg --gt targets/test/GTC_3.tif
```

Trained on a 6 GB RTX 4050 Laptop GPU (mixed precision, ~14 s/epoch). The results
above are from a 40-epoch run (best checkpoint at epoch 35, val mIoU 0.881).
