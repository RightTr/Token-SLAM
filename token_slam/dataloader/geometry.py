"""Eight-view geometry episodes from a JSON sequence manifest.

Each sequence has one 3x3 pixel-space K, a positive depth_scale, and ordered frames
with image/depth paths and camera-to-world poses. Depth is camera-z after scaling.
Paths are relative to the manifest. Images and depth must be upright and registered.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .base import BaseDataset


class GeometryEpisodes(BaseDataset):
    def __init__(self, manifest, views=8, size=(224, 336), strides=(1, 2, 4)):
        super().__init__(size)
        self.root = Path(manifest).resolve().parent
        self.sequences = json.loads(Path(manifest).read_text())
        self.windows = [(si, start, stride)
                        for si, seq in enumerate(self.sequences)
                        for stride in strides
                        for start in range(len(seq["frames"]) - (views - 1) * stride)]
        self.views = views

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        si, start, stride = self.windows[index]
        seq = self.sequences[si]
        frames = seq["frames"][start:start + self.views * stride:stride]
        images, depths, poses, masks = [], [], [], []
        K = torch.tensor(seq["intrinsics"], dtype=torch.float32)
        source_size = None
        for frame in frames:
            image = self.read_image(self.root / frame["image"])
            source_size = source_size or image.shape[-2:]
            if image.shape[-2:] != source_size:
                raise ValueError("one sequence must use one image size and one intrinsics matrix")
            path = self.root / frame["depth"]
            if path.suffix == ".npy":
                raw = np.load(path)
            else:
                with Image.open(path) as depth_image:
                    raw = np.asarray(depth_image)
            if raw.shape != source_size:
                raise ValueError(f"depth and image sizes differ: {path}")
            depth = torch.from_numpy(np.asarray(raw, dtype=np.float32).copy()) * float(seq["depth_scale"])
            valid = torch.isfinite(depth) & (depth > 0)
            depth = torch.where(valid, depth, 0)
            images.append(self.resize_image(image, self.size))
            depth = F.interpolate(depth[None, None], self.size, mode="nearest")[0, 0]
            valid = F.interpolate(valid[None, None].float(), self.size, mode="nearest")[0, 0].bool()
            depths.append(depth)
            masks.append(valid)
            poses.append(torch.tensor(frame["pose"], dtype=torch.float32))
        h, w = source_size
        K[0] *= self.size[1] / w
        K[1] *= self.size[0] / h
        return dict(images=torch.stack(images), intrinsics=K, poses=torch.stack(poses),
                    depth=torch.stack(depths), valid_mask=torch.stack(masks))
