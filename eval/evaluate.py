"""Export graph streaming results; poses use the first camera's coordinate frame."""
import csv
import numpy as np
from scipy.spatial.transform import Rotation

def save_trajectory(path, frames, arrival=True):
    with open(path, 'w') as out:
        for f in frames:
            pose = (f.T_WC_arrival if arrival else f.T_WC).numpy()
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            out.write(' '.join(map(str, [f.timestamp, *pose[:3, 3], *q])) + '\n')

def save_log(path, rows):
    if not rows: return
    with open(path, 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def align_sim3(estimate, reference):
    """Return scale, rotation and translation aligning Nx3 estimate to reference."""
    estimate, reference = np.asarray(estimate, dtype=float), np.asarray(reference, dtype=float)
    if estimate.shape != reference.shape or estimate.ndim != 2 or estimate.shape[1] != 3 or len(estimate) < 3:
        raise ValueError('expected matching Nx3 trajectories with at least three points')
    x, y = estimate - estimate.mean(0), reference - reference.mean(0)
    variance = np.sum(x*x) / len(x)
    if variance < 1e-15: raise ValueError('degenerate estimated trajectory')
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.ones(3); sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = (singular @ sign) / variance
    return scale, rotation, reference.mean(0) - scale * rotation @ estimate.mean(0)

def trajectory_metrics(estimated, reference, delta=1):
    """Sim(3)-aligned translation ATE and relative translation/rotation RMSE."""
    estimated, reference = np.asarray(estimated), np.asarray(reference)
    if estimated.shape != reference.shape or estimated.ndim != 3 or estimated.shape[1:] != (4, 4):
        raise ValueError('expected matching Nx4x4 poses')
    if not 0 < delta < len(estimated): raise ValueError('invalid RPE delta')
    scale, rotation, translation = align_sim3(estimated[:, :3, 3], reference[:, :3, 3])
    aligned = estimated.copy()
    aligned[:, :3, :3] = rotation @ estimated[:, :3, :3]
    aligned[:, :3, 3] = scale * (estimated[:, :3, 3] @ rotation.T) + translation
    ate = np.linalg.norm(aligned[:, :3, 3] - reference[:, :3, 3], axis=1)
    e_rel = np.linalg.inv(aligned[:-delta]) @ aligned[delta:]
    r_rel = np.linalg.inv(reference[:-delta]) @ reference[delta:]
    error = np.linalg.inv(r_rel) @ e_rel
    trans = np.linalg.norm(error[:, :3, 3], axis=1)
    rot = Rotation.from_matrix(error[:, :3, :3]).magnitude()
    rmse = lambda x: float(np.sqrt(np.mean(x*x)))
    return {'sim3_ate_rmse': rmse(ate), 'rpe_translation_rmse': rmse(trans),
            'rpe_rotation_rmse_rad': rmse(rot), 'sim3_scale': float(scale)}

def depth_metrics(predicted, reference, mask=None):
    predicted, reference = np.asarray(predicted), np.asarray(reference)
    if predicted.shape != reference.shape: raise ValueError('depth shapes differ')
    valid = np.isfinite(predicted) & np.isfinite(reference) & (reference > 0) & (predicted > 0)
    if mask is not None: valid &= np.asarray(mask, dtype=bool)
    if not valid.any(): raise ValueError('no valid depth samples')
    error = predicted[valid] - reference[valid]
    return {'depth_rmse': float(np.sqrt(np.mean(error ** 2))),
            'depth_abs_rel': float(np.mean(np.abs(error) / reference[valid]))}
