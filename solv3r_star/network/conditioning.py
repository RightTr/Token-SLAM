"""Spatial conditioning for the pose and depth decoders."""
from __future__ import annotations

import torch
from torch import nn


def camera_rays(K, h, w, device):
    y, x = torch.meshgrid(torch.arange(h, device=device) + .5,
                          torch.arange(w, device=device) + .5, indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    return torch.einsum("ij,hwj->hwi", torch.linalg.inv(K.float()), pixels)


class SpatialAdaLN(nn.Module):
    """Zero-initialized residual modulation at each decoder token."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.modulation = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        gamma, beta = self.modulation(condition).chunk(2, dim=-1)
        return x + gamma * self.norm(x) + beta


class BidirectionalAdaLN(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.depth_to_pose = nn.ModuleList(SpatialAdaLN(dim) for _ in range(depth))
        self.pose_to_depth = nn.ModuleList(SpatialAdaLN(dim) for _ in range(depth))
