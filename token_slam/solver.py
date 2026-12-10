"""Thin wrapper around the pinned upstream Solv3R solver primitives."""
import torch
from token_slam.solv3r.model import autocast, cameras_from_pose_enc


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

    @torch.no_grad()
    def solve(self, z, ctx, held_count, calls, token_map, ids, frame_id=None):
        with autocast():
            if held_count:
                rows = list(range(held_count)); active = list(range(held_count, len(ids)))
                cache = self.build_cache(token_map, ids[:held_count], z[rows], ctx.subset(rows), frame_id)
                current, active_ctx = z[active], ctx.subset(active)
                for _ in range(calls): current = self.model.step_cached(current, active_ctx, cache)
                z[active] = current
            else:
                for _ in range(calls): z = self.model.step(z, ctx)
        return z

    def cameras(self, z, ctx): return self.model.decode_cameras(z, ctx)
    def decode(self, z, ctx): return self.model.decode(z, ctx)
