"""Thin wrapper around the pinned upstream Solv3R solver primitives."""
import torch
from token_slam.solv3r_star.model import autocast, cameras_from_pose_enc


def _relative(pose_enc, hw):
    """Camera rotations and centers relative to the first view."""
    c2w, K = cameras_from_pose_enc(pose_enc, hw)
    c2w = c2w.double()
    R0, C0 = c2w[0, :3, :3], c2w[0, :3, 3]
    return R0.T[None] @ c2w[:, :3, :3], (c2w[:, :3, 3] - C0[None]) @ R0, K


class TokenSolver:
    def __init__(self, model):
        self.model = model
        self.cache = None
        self.cache_key = None
        self.cache_events = []

    @torch.no_grad()
    def encode(self, image, reference=False):
        return self.model.encode(image[None], reference_first=reference)

    def build_cache(self, token_map, ids, z, ctx, frame_id):
        key = tuple((fid, token_map.frames[fid].version) for fid in ids)
        if key != self.cache_key:
            with autocast(): self.cache = self.model.cache(z, ctx)
            self.cache_key = key
            self.cache_events.append({'frame_id': frame_id, 'held': list(ids), 'versions': [v for _, v in key]})
        return self.cache

    def invalidate(self):
        self.cache = self.cache_key = None

    @torch.no_grad()
    def solve(self, z, ctx, held_count, calls, token_map, ids, refresh=False, frame_id=None):
        with autocast():
            if held_count and not refresh:
                rows = list(range(held_count)); active = list(range(held_count, len(ids)))
                cache = self.build_cache(token_map, ids[:held_count], z[rows], ctx.subset(rows), frame_id)
                current, active_ctx = z[active], ctx.subset(active)
                for _ in range(calls): current = self.model.step_cached(current, active_ctx, cache)
                z[active] = current
            else:
                for _ in range(calls): z = self.model.step(z, ctx)
                if refresh: self.invalidate()
        return z

    def residual(self, z, ctx, rows): return self.model.residual(z, ctx, rows=rows)
    def cameras(self, z, ctx): return self.model.decode_cameras(z, ctx)
    def decode(self, z, ctx): return self.model.decode(z, ctx)

    @torch.no_grad()
    def redecode_legacy(self, token_map, ids, *, scale, reference_pose):
        """Re-decode imported nodes given a known scale and world pose for reference 0.

        Legacy files do not preserve each node's decoding scale; require the caller to
        supply the alignment rather than silently presenting local coordinates as world geometry.
        """
        ids = list(ids)
        reference_pose = torch.as_tensor(reference_pose).cpu()
        selected = [0] + [i for i in ids if i != 0]
        versions = {i: token_map.frames[i].version for i in ids}
        z, ctx = token_map.gather(selected, self.model.device)
        R, C, K = _relative(self.cameras(z, ctx), token_map.hw)
        ref_R, ref_t = reference_pose[:3, :3], reference_pose[:3, 3]
        proposals = {}
        for fid in ids:
            row = selected.index(fid)
            prediction = self.decode(z[row:row+1], ctx.subset([row]))
            pose = torch.eye(4, dtype=R.dtype)
            pose[:3, :3] = ref_R.to(R.dtype) @ R[row]
            pose[:3, 3] = ref_R.to(C.dtype) @ (scale * C[row]) + ref_t.to(C.dtype)
            proposals[fid] = dict(version=versions[fid], pose=pose, intrinsics=K[row],
                                  depth=scale * prediction['depth'][0, ..., 0].float().cpu(),
                                  confidence=prediction['depth_conf'][0].float().cpu())
        token_map.commit_geometry(proposals)
