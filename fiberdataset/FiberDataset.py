import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

# Label patches are single-channel class-index maps (NOT RGB):
#   0 = 0deg Fiber, 1 = Resin, 2 = 90deg Fiber, 3 = Other
NUM_CLASSES = 4


class FiberDataset(Dataset):
    """512x512 CFRP patches: RGB images + class-index label masks.

    With an albumentations `transform`, returns (image [C,H,W] float tensor,
    label [H,W] long tensor). Without one, returns the raw numpy arrays
    (HWC uint8 image, HW uint8 label) -- handy for stats computation / inspection.
    """

    def __init__(self, img_dir, lbl_dir, transform=None):
        self.img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        self.lbl_paths = sorted(glob.glob(os.path.join(lbl_dir, "*.png")))
        assert len(self.img_paths) == len(self.lbl_paths), (
            f"image/label count mismatch: {len(self.img_paths)} vs {len(self.lbl_paths)}"
        )
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = np.array(Image.open(self.img_paths[idx]).convert("RGB"))
        lbl = np.array(Image.open(self.lbl_paths[idx]), dtype=np.uint8)

        if self.transform is None:
            return img, lbl

        augmented = self.transform(image=img, mask=lbl)
        return augmented["image"], augmented["mask"].long()
