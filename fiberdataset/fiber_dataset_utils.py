import torch
import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2


def compute_mean_std(dataset, batch_size):
    """Per-channel mean/std over a dataset of raw (HWC uint8) image patches."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_pixels = 0

    for imgs, _ in tqdm.tqdm(loader):
        imgs = imgs.float() / 255.0       # scale
        imgs = imgs.permute(0, 3, 1, 2)   # HWC -> CHW
        b, c, h, w = imgs.shape
        total_pixels += b * h * w
        mean += imgs.sum(dim=[0, 2, 3])
        std += (imgs ** 2).sum(dim=[0, 2, 3])

    mean /= total_pixels
    std = torch.sqrt(std / total_pixels - mean ** 2)
    return mean, std


def get_transformations(mean, std, mode: str = "train"):
    """Albumentations pipeline. Augmentation on 'train' only; 'val'/'eval'/'test'
    just normalize + tensor-ize so evaluation metrics stay honest."""
    mode = mode.lower()

    if mode == "train":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    if mode in ("val", "eval", "test"):
        return A.Compose([
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    raise ValueError(f"Invalid mode '{mode}'. Use 'train', 'val', or 'test'.")
