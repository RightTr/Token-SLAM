"""Stage 1 geometry losses in one historical-window scale and reference frame."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from token_slam.solv3r_star.network.cameras import pose_enc_to_extri_intri, to4x4


def predicted_poses(pred):
    extrinsics, _ = pose_enc_to_extri_intri(pred["pose_enc"].float())
    return to4x4(extrinsics)


def episode_targets(batch, old, old_count):
    """Align GT once to the old prediction; never realign individual branches."""
    gt_depth = batch["depth"].float()
    valid = batch["valid_mask"][:old_count] & (gt_depth[:old_count] > 0)
    ratio = old["depth"][:old_count, ..., 0].float()[valid] / gt_depth[:old_count][valid]
    if ratio.numel() == 0:
        raise ValueError("historical views have no valid GT depth")
    scale = ratio.median().detach()
    poses = torch.linalg.inv(batch["poses"][0].float()) @ batch["poses"].float()
    poses = poses.clone()
    poses[:, :3, 3] *= scale
    poses = predicted_poses(old)[0].detach() @ poses
    return poses, gt_depth * scale


def pose_distance(pred, target):
    relative = pred[..., :3, :3].transpose(-1, -2) @ target[..., :3, :3]
    skew = torch.stack((relative[..., 2, 1] - relative[..., 1, 2],
                        relative[..., 0, 2] - relative[..., 2, 0],
                        relative[..., 1, 0] - relative[..., 0, 1]), dim=-1)
    sine = 0.5 * torch.linalg.vector_norm(skew, dim=-1)
    cosine = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
    angle = torch.atan2(sine, cosine)
    translation = (pred[..., :3, 3] - target[..., :3, 3]).abs().mean(-1)
    return angle + translation


def depth_distance(pred, target, weight):
    diff = (pred.clamp_min(1e-6).log() - target.clamp_min(1e-6).log()).abs()
    return (diff * weight).sum() / weight.sum().clamp_min(1)


def consistency(points, gt_depth, gt_poses, K, valid, stride=14):
    """Adjacent-view agreement at GT-visible correspondences, using original ray pointmaps."""
    s, h, w = gt_depth.shape
    ys = torch.arange(0, h, stride, device=points.device)
    xs = torch.arange(0, w, stride, device=points.device)
    y, x = torch.meshgrid(ys + .5, xs + .5, indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    rays = torch.einsum("ij,hwj->hwi", torch.linalg.inv(K.float()), pixels)
    losses = []
    for i in range(s - 1):
        source_depth = gt_depth[i, ys[:, None], xs[None, :]]
        local = rays * source_depth[..., None]
        relative = torch.linalg.inv(gt_poses[i + 1]) @ gt_poses[i]
        target = torch.einsum("ij,hwj->hwi", relative[:3, :3], local) + relative[:3, 3]
        projected = torch.einsum("ij,hwj->hwi", K, target)
        uv = projected[..., :2] / projected[..., 2:].clamp_min(1e-6)
        grid = torch.stack((2 * uv[..., 0] / w - 1, 2 * uv[..., 1] / h - 1), dim=-1)[None]
        sampled_depth = F.grid_sample(gt_depth[i + 1][None, None], grid, align_corners=False)[0, 0]
        sampled_valid = F.grid_sample(valid[i + 1][None, None].float(), grid, mode="nearest",
                                      align_corners=False)[0, 0] > .5
        visible = (valid[i, ys[:, None], xs[None, :]] & sampled_valid & (target[..., 2] > 0)
                   & ((sampled_depth - target[..., 2]).abs() < .05 * target[..., 2]))
        sampled_points = F.grid_sample(points[i + 1].float().permute(2, 0, 1)[None], grid,
                                       align_corners=False)[0].permute(1, 2, 0)
        error = torch.sqrt((points[i, ys[:, None], xs[None, :]].float() - sampled_points).square().sum(-1) + 1e-4)
        losses.append((error * visible).sum() / visible.sum().clamp_min(1))
    return torch.stack(losses).mean()


def stage1_loss(mode, pred, old, batch, target_poses, target_depth, n_old, weights):
    poses = predicted_poses(pred)
    old_poses = predicted_poses(old).detach()
    depth = pred["depth"][..., 0].float()
    old_depth = old["depth"][..., 0].float().detach()
    valid = batch["valid_mask"]
    pose_gt = pose_distance(poses, target_poses)
    depth_gt = (depth.clamp_min(1e-6).log() - target_depth.clamp_min(1e-6).log()).abs()
    depth_gt = (depth_gt * valid).flatten(1).sum(-1) / valid.flatten(1).sum(-1).clamp_min(1)
    terms = {}
    if mode == "pose":
        quality = torch.exp(-pose_distance(old_poses, target_poses[:n_old]).detach() / weights["pose_quality_tau"])
        terms["preserve"] = (pose_distance(poses[:n_old], old_poses) * quality).sum() / quality.sum().clamp_min(1e-6)
        terms["old_gt"] = pose_gt[:n_old].mean()
        terms["new_gt"] = pose_gt[n_old:].mean()
        terms["free_gt"] = depth_gt.mean()
    else:
        quality = torch.exp(-(old_depth[:n_old].clamp_min(1e-6).log()
                              - target_depth[:n_old].clamp_min(1e-6).log()).abs().detach()
                            / weights["depth_quality_tau"])
        confidence = old["depth_conf"][:n_old].float().detach()
        weight = valid[:n_old] * confidence * quality
        terms["preserve"] = depth_distance(depth[:n_old], old_depth[:n_old], weight)
        terms["old_gt"] = depth_gt[:n_old].mean()
        terms["new_gt"] = depth_gt[n_old:].mean()
        terms["free_gt"] = pose_gt.mean()
    terms["consistency"] = consistency(pred["world_points"], target_depth, target_poses,
                                       batch["intrinsics"], valid)
    total = (weights["preserve"] * terms["preserve"] + weights["old_gt"] * terms["old_gt"]
             + weights["new_gt"] * terms["new_gt"] + weights["free_gt"] * terms["free_gt"]
             + weights["consistency"] * terms["consistency"])
    return total, {key: value.detach() for key, value in terms.items()}
