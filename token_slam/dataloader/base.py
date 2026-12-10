"""Common image preprocessing for monocular datasets."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    def __init__(self, size=None):
        self.size = tuple(size) if size is not None else None

    @staticmethod
    def read_image(path):
        with Image.open(Path(path)) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
        return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255

    @staticmethod
    def resize_image(image, size):
        return F.interpolate(image[None], size=size, mode="bilinear",
                             align_corners=False, antialias=True)[0]

    def load_image(self, path):
        image = self.read_image(path)
        return self.resize_image(image, self.size) if self.size else image
