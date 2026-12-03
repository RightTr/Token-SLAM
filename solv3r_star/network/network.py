# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: the encoder, view tokens and output heads of DVLT around the Solv3R block; no step schedule,
# training or configuration code.
"""The Solv3R network: image encoder, solver block, output heads."""
from __future__ import annotations

import torch
from torch import nn

from .block import SolverBlock
from .cameras import pose_enc_to_extri_intri, to4x4
from .conditioning import BidirectionalAdaLN, DepthPatchEncoder, PoseEncoder, camera_rays
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead
from .rope import PositionGetter, RotaryPositionEmbedding2D

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class Solv3RNetwork(nn.Module):
    """Every view is a token sequence [camera token, 4 register tokens, patch tokens] of width C.

    encoder      DINOv2 ViT-B/14 image features (frozen, from DVLT)
    block        the Solv3R block, applied once per solver call to the states of all views
    ray_head     dense rays (direction, origin) per pixel     \
    depth_head   dense depth and its confidence per pixel      } output heads (frozen, from DVLT)
    camera_head  pose encoding from the camera token          /
    """

    def __init__(self, patch_size=14, embed_dim=768, num_heads=12, num_register_tokens=4, head_dim=384, head_depth=2,
                 head_heads=6, decode_chunk_size=8):
        super().__init__()
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.patch_start_idx = 1 + num_register_tokens
        self.decode_chunk_size = decode_chunk_size

        self.encoder = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim, num_register_tokens=num_register_tokens)
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.position_getter = PositionGetter()
        self.camera_token = nn.Parameter(torch.zeros(1, 2, 1, embed_dim))     # [reference view, other views]
        self.register_token = nn.Parameter(torch.zeros(1, 1, num_register_tokens, embed_dim))
        self.block = SolverBlock(embed_dim, num_heads, rope=self.rope)
        head_kw = dict(in_dim=embed_dim, embed_dim=head_dim, depth=head_depth, num_heads=head_heads,
                       patch_size=patch_size, rope=self.rope)
        self.ray_head = DecoderHead(out_dim=6, head_type="linear", **head_kw)
        self.depth_head = DecoderHead(out_dim=2, head_type="conv", **head_kw)
        self.camera_head = CameraHead(head_dim, head_dim, pose_dim=9)
        self.conditioning = BidirectionalAdaLN(head_dim, head_depth)
        self.pose_encoder = PoseEncoder(head_dim)
        self.depth_encoder = DepthPatchEncoder(head_dim, patch_size, self.patch_start_idx)
        self.register_buffer("_mean", torch.FloatTensor(_RESNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.FloatTensor(_RESNET_STD).view(1, 3, 1, 1), persistent=False)

    # ------------------------------------------------------------------ inputs
    def encode_images(self, images):
        """images (S, 3, H, W) in [0, 1] -> patch features (S, H/14 * W/14, C)."""
        return self.encoder((images - self._mean) / self._std)

    def view_tokens(self, S, reference_first=True):
        """Camera and register tokens (S, 5, C). With reference_first, view 0 takes the reference camera token."""
        reg = self.register_token.expand(1, S, -1, -1).reshape(S, self.num_register_tokens, -1)
        if reference_first:
            cam = torch.cat([self.camera_token[:, 0:1].expand(1, 1, -1, -1),
                             self.camera_token[:, 1:2].expand(1, S - 1, -1, -1)], dim=1).reshape(S, 1, -1)
        else:
            cam = self.camera_token[0, 1:2].expand(S, -1, -1)
        return torch.cat([cam, reg], dim=1)

    def rope_positions(self, S, H, W, device):
        """(S, P, 2) patch-grid positions (from 1); the camera and register tokens sit at 0."""
        pos = self.position_getter(S, H // self.patch_size, W // self.patch_size, device) + 1
        special = torch.zeros(S, self.patch_start_idx, 2, device=device, dtype=pos.dtype)
        return torch.cat([special, pos], dim=1)

    # ------------------------------------------------------------------ outputs
    def _tokens(self, z, pos, depth=None, poses=None, K=None, run_pose=True, run_depth=True):
        """Run only the requested branches; implicit cross-branch features are detached."""
        pose = self.ray_head.proj_in(z) if run_pose else None
        dense = self.depth_head.proj_in(z) if run_depth else None
        fixed_pose = self.pose_encoder(poses, z.shape[1]) if poses is not None else None
        fixed_depth = self.depth_encoder(depth, K) if depth is not None else None
        for i, (pose_block, depth_block) in enumerate(zip(self.ray_head.blocks, self.depth_head.blocks)):
            p = pose_block(pose, pos=pos) if pose is not None else None
            d = depth_block(dense, pos=pos) if dense is not None else None
            pose_condition = fixed_pose if fixed_pose is not None else p
            depth_condition = fixed_depth if fixed_depth is not None else d
            if p is not None and depth_condition is not None:
                p = self.conditioning.depth_to_pose[i](p, depth_condition.detach() if depth is None else depth_condition)
            if d is not None and pose_condition is not None:
                d = self.conditioning.pose_to_depth[i](d, pose_condition.detach() if poses is None else pose_condition)
            pose, dense = p, d
        return pose, dense

    def decode_intrinsics(self, z, H, W, pos):
        """Predict one shared K from the original camera head when K is not supplied."""
        pose_enc = self.decode_cameras(z, pos).float()
        _, K = pose_enc_to_extri_intri(pose_enc, (H, W))
        return K.mean(dim=0)

    def decode_pose(self, z, H, W, pos, depth=None, K=None):
        if depth is not None and K is None:
            K = self.decode_intrinsics(z, H, W, pos)
        pose, _ = self._tokens(z, pos, depth=depth, K=K, run_depth=False)
        pose_enc = self.camera_head(pose[:, 0]).float()
        extrinsics, _ = pose_enc_to_extri_intri(pose_enc, (H, W))
        return to4x4(extrinsics)

    def decode_depth(self, z, H, W, pos, poses=None):
        _, dense = self._tokens(z, pos, poses=poses, run_pose=False)
        output = self.depth_head.dense(dense, H, W, self.patch_start_idx)
        return torch.exp(output[:, :1].clamp(max=15.0)).movedim(1, -1)

    def decode(self, z, H, W, pos, K=None, poses=None, depth=None):
        """Joint decoder with optional fixed geometry; returns the original output dictionary."""
        S = z.shape[0]
        if K is None and depth is not None:
            K = self.decode_intrinsics(z, H, W, pos)
        rays, depths, cam_tokens = [], [], []
        for s in range(0, S, self.decode_chunk_size):
            f, p = z[s:s + self.decode_chunk_size], pos[s:s + self.decode_chunk_size]
            pose_features, depth_features = self._tokens(
                f, p, depth=None if depth is None else depth[s:s + self.decode_chunk_size],
                poses=None if poses is None else poses[s:s + self.decode_chunk_size], K=K)
            rays.append(self.ray_head.dense(pose_features, H, W, self.patch_start_idx))
            depths.append(self.depth_head.dense(depth_features, H, W, self.patch_start_idx))
            cam_tokens.append(pose_features[:, 0])
        rays = torch.cat(rays).movedim(1, -1).contiguous().view(S, H, W, 6)
        depth_logits, conf = torch.cat(depths).movedim(1, -1).contiguous().split([1, 1], dim=-1)
        depth = (torch.exp(depth_logits.clamp(max=15.0)).view(S, H, W, 1)
                 if depth is None else depth.reshape(S, H, W, 1))
        conf = (torch.exp(conf.squeeze(-1)) + 1.0).view(S, H, W)
        pose_enc = self.camera_head(torch.cat(cam_tokens)).float()
        extrinsics, predicted_K = pose_enc_to_extri_intri(pose_enc, (H, W))
        if K is None:
            K = predicted_K.mean(dim=0)
        c2w = to4x4(extrinsics) if poses is None else poses
        local = camera_rays(K, H, W, z.device)[None] * depth.float()
        world_points = torch.einsum("sij,shwj->shwi", c2w[:, :3, :3].float(), local) + c2w[:, None, None, :3, 3]
        return {
            "world_points": world_points,
            "world_points_conf": conf,
            "depth": depth,
            "depth_conf": conf,
            "rays": rays,
            "pose_enc": pose_enc,
            "poses": c2w,
            "intrinsics": K,
        }

    def decode_cameras(self, z, pos):
        """Pose encodings (S, 9) only: the ray-head transformer and the camera head, without the dense outputs."""
        tokens = [self.ray_head.tokens(z[s:s + self.decode_chunk_size], pos[s:s + self.decode_chunk_size])[:, 0]
                  for s in range(0, z.shape[0], self.decode_chunk_size)]
        return self.camera_head(torch.cat(tokens))
