"""TUM RGB-D sequence loader."""

from bisect import bisect_left
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .base import BaseDataset


def _read_index(path):
    return [(float(parts[0]), parts[1:]) for line in path.read_text().splitlines()
            if (parts := line.split()) and not line.lstrip().startswith("#")]


def _nearest(entries, times, timestamp, max_time_diff):
    i = bisect_left(times, timestamp)
    candidates = entries[max(0, i - 1):i + 1]
    match = min(candidates, key=lambda item: abs(item[0] - timestamp))
    return match if abs(match[0] - timestamp) <= max_time_diff else None


def _pose(values):
    tx, ty, tz, x, y, z, w = map(float, values)
    q = torch.tensor([x, y, z, w], dtype=torch.float32)
    x, y, z, w = (q / q.norm()).tolist()
    pose = torch.eye(4, dtype=torch.float32)
    pose[:3, :3] = torch.tensor([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    pose[:3, 3] = torch.tensor([tx, ty, tz])
    return pose


class TUMRGBDDataset(BaseDataset):
    """RGB/depth frames with optional camera-to-world ground truth.

    A sample contains image, depth in meters, valid_mask, intrinsics and timestamp.
    When groundtruth.txt exists, it also contains pose. K defaults to the TUM
    recommended ROS calibration for pre-registered RGB-D images.
    """

    def __init__(self, root, size=None, intrinsics=None, max_time_diff=0.02,
                 stride=1, max_frames=None):
        super().__init__(size)
        self.root = Path(root)
        rgb = _read_index(self.root / "rgb.txt")
        depth = _read_index(self.root / "depth.txt")
        depth_times = [entry[0] for entry in depth]
        gt_path = self.root / "groundtruth.txt"
        groundtruth = _read_index(gt_path) if gt_path.exists() else None
        gt_times = [entry[0] for entry in groundtruth] if groundtruth else None
        self.frames = []
        for timestamp, rgb_path in rgb:
            depth_match = _nearest(depth, depth_times, timestamp, max_time_diff)
            pose_match = _nearest(groundtruth, gt_times, timestamp, max_time_diff) if groundtruth else None
            if depth_match and (groundtruth is None or pose_match):
                self.frames.append((timestamp, rgb_path[0], depth_match[1][0],
                                    _pose(pose_match[1]) if pose_match else None))
        self.frames = self.frames[::stride][:max_frames]
        self.K = torch.tensor(intrinsics if intrinsics is not None else
                              [[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]],
                              dtype=torch.float32)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        timestamp, rgb_path, depth_path, pose = self.frames[index]
        image = self.read_image(self.root / rgb_path)
        h, w = image.shape[-2:]
        with Image.open(self.root / depth_path) as depth_image:
            depth = torch.from_numpy(np.asarray(depth_image, dtype=np.float32).copy()) / 5000.0
        size = self.size or (h, w)
        K = self.K.clone()
        K[0] *= size[1] / w
        K[1] *= size[0] / h
        sample = dict(timestamp=timestamp, image=self.resize_image(image, size),
                      depth=F.interpolate(depth[None, None], size, mode="nearest")[0, 0],
                      intrinsics=K)
        sample["valid_mask"] = sample["depth"] > 0
        if pose is not None:
            sample["pose"] = pose
        return sample
