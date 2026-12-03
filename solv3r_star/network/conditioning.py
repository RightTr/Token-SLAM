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


class PoseEncoder(nn.Module):
    """Broadcast an explicit camera-to-world pose across spatial tokens."""

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(12, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, poses, tokens):
        pose = poses[..., :3, :4].reshape(poses.shape[0], 12).float()
        return self.mlp(pose).unsqueeze(1).expand(-1, tokens, -1)


class DepthPatchEncoder(nn.Module):
    """Patch embeddings of camera-local 3D points from an explicit depth map."""

    def __init__(self, dim, patch_size, special_tokens):
        super().__init__()
        self.special_tokens = special_tokens
        self.embed = nn.Conv2d(4, dim, patch_size, stride=patch_size)

    def forward(self, depth, K):
        if depth.ndim == 4:
            depth = depth[..., 0]
        s, h, w = depth.shape
        depth = depth.float()[..., None]
        points = camera_rays(K, h, w, depth.device)[None] * depth
        features = torch.cat((points, depth), dim=-1).permute(0, 3, 1, 2)
        patches = self.embed(features).flatten(2).transpose(1, 2)
        special = patches.mean(dim=1, keepdim=True).expand(s, self.special_tokens, -1)
        return torch.cat((special, patches), dim=1)
