"""Mutual DINO patch matching on the fixed image encoding."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PatchEdge:
    source_id: int
    target_id: int
    source_patch: torch.Tensor
    target_patch: torch.Tensor
    confidence: torch.Tensor


@torch.no_grad()
def match_patches(source_id, target_id, source_x0, target_x0, patch_start_idx,
                  min_similarity=0.7, min_margin=0.03):
    source = F.normalize(source_x0[patch_start_idx:].float(), dim=-1)
    target = F.normalize(target_x0[patch_start_idx:].to(source.device).float(), dim=-1)
    scores = source @ target.T
    forward = scores.topk(2, dim=1)
    backward = scores.topk(2, dim=0)
    source_patch = torch.arange(len(source), device=scores.device)
    target_patch = forward.indices[:, 0]
    mutual = backward.indices[0, target_patch] == source_patch
    confident = (forward.values[:, 0] >= min_similarity)
    confident &= forward.values[:, 0] - forward.values[:, 1] >= min_margin
    confident &= backward.values[0, target_patch] - backward.values[1, target_patch] >= min_margin
    keep = mutual & confident
    return PatchEdge(source_id, target_id, source_patch[keep].cpu(), target_patch[keep].cpu(),
                     forward.values[keep, 0].cpu())
