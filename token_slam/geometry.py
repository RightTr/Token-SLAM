"""Checked Sim(3) alignment for future local mapping; no solver side effects."""
import numpy as np
from ..eval.evaluate import align_sim3


def align_boundaries(local, world, *, min_spread=1e-6, min_rank_ratio=1e-3,
                     min_scale=0.1, max_scale=10.0, max_relative_error=0.1):
    """Fit Sim(3) to >=3 non-collinear camera centers, rejecting weak alignments."""
    local, world = np.asarray(local, dtype=float), np.asarray(world, dtype=float)
    if local.shape != world.shape or local.ndim != 2 or local.shape[1] != 3 or len(local) < 3:
        raise ValueError('at least three corresponding 3D centers are required')
    if not np.isfinite(local).all() or not np.isfinite(world).all():
        raise ValueError('boundary centers must be finite')
    for points in (local, world):
        sv = np.linalg.svd(points - points.mean(0), compute_uv=False)
        if sv[0] < min_spread or sv[1] / sv[0] < min_rank_ratio:
            raise ValueError('degenerate boundary centers')
    scale, rotation, translation = align_sim3(local, world)
    if not np.isfinite(scale) or not min_scale <= scale <= max_scale:
        raise ValueError('alignment scale is outside the accepted range')
    aligned = scale * (local @ rotation.T) + translation
    rmse = float(np.sqrt(np.mean(np.sum((aligned - world)**2, axis=1))))
    spread = float(np.sqrt(np.mean(np.sum((world-world.mean(0))**2, axis=1))))
    relative_error = rmse / max(spread, min_spread)
    if relative_error > max_relative_error:
        raise ValueError('boundary alignment residual is too large')
    return {'scale': scale, 'rotation': rotation, 'translation': translation,
            'rmse': rmse, 'relative_error': relative_error}


def apply_alignment(pose, depth, alignment):
    """Map c2w pose and depth together using an accepted Sim(3)."""
    pose = np.asarray(pose, dtype=float).copy()
    if pose.shape != (4, 4): raise ValueError('pose must be 4x4')
    scale, rotation, translation = alignment['scale'], alignment['rotation'], alignment['translation']
    pose[:3, :3] = rotation @ pose[:3, :3]
    pose[:3, 3] = scale * (rotation @ pose[:3, 3]) + translation
    return pose, None if depth is None else scale * np.asarray(depth)
