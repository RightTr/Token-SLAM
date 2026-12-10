"""Graph-guided Token-SLAM with one active tracking view."""

import time
from dataclasses import dataclass

import numpy as np
import torch

from .map import Keyframe, TokenMap
from .solver import TokenSolver, _relative
from .tracker import GraphTracker


@dataclass
class StreamResult:
    c2w: np.ndarray
    c2w_exit: np.ndarray
    intrinsics: np.ndarray
    depth: np.ndarray
    depth_conf: np.ndarray
    dense_frame_mask: np.ndarray
    ms_per_frame: float = 0.0


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class TokenSLAM:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.solver = TokenSolver(model)
        self.tracker = GraphTracker(model, config)
        self.map = None
        self.t = -1
        self.arrival = {}
        self.latest_keyframes = []
        self.last_correction = None
        self.logs, self.times = [], []

    @torch.no_grad()
    def push(self, image, timestamp=None):
        self.t += 1
        t, c = self.t, self.config
        ctx1 = self.solver.encode(image, reference=t == 0)
        if self.map is None:
            self.map = TokenMap((ctx1.H, ctx1.W))
            self.map.observation_graph = self.tracker.graph
        if self.map.hw != (ctx1.H, ctx1.W):
            raise ValueError("image dimensions changed")

        persistent = t < c.anchors or t % c.keyframe_stride == 0
        frame = Keyframe(t, float(t if timestamp is None else timestamp),
                         ctx1.x0[0].detach(), ctx1.pos[0].detach(), persistent=persistent)
        self.map.insert(frame)
        candidates = self.latest_keyframes[-c.max_candidate_views:]
        recent = self.latest_keyframes[-c.recent:]
        matches = self.tracker.observe(self.map, t, candidates)
        if persistent:
            self.latest_keyframes.append(t)
        if t < c.anchors - 1:
            return []
        if t == c.anchors - 1:
            return self._bootstrap(matches)
        return self._track(matches, recent)

    def _bootstrap(self, matches):
        c = self.config
        self.map.anchor_ids = list(range(c.anchors))
        ids = self.map.anchor_ids
        z, ctx = self.map.gather(ids, self.model.device)
        _sync(self.model.device)
        started = time.perf_counter()
        z = self.solver.solve(z, ctx, 0, c.anchor_calls, self.map, ids, frame_id=self.t)
        R, C, K = _relative(self.solver.cameras(z, ctx), self.map.hw)
        prediction = self.solver.decode(z, ctx)
        _sync(self.model.device)
        self.times.append(1000 * (time.perf_counter() - started))
        proposals = {}
        for row, fid in enumerate(ids):
            pose = torch.eye(4, dtype=R.dtype)
            pose[:3, :3], pose[:3, 3] = R[row], C[row]
            proposals[fid] = dict(z=z[row], pose=pose, intrinsics=K[row],
                                  depth=prediction['depth'][row, ..., 0].float().cpu(),
                                  confidence=prediction['depth_conf'][row].float().cpu(),
                                  calls=c.anchor_calls)
        self.map.commit(proposals)
        for fid in ids:
            pose, K, depth, confidence = self.map.geometry(fid)
            self.arrival[fid] = (pose, K, depth, confidence)
        self.last_correction = (z[-1] - ctx.x0[-1]).detach().cpu()
        self.map.offload(ids)
        self.logs.append(dict(frame_id=self.t, held=[], active=ids, matches=matches,
                              calls=c.anchor_calls, view_updates=c.anchor_calls * len(ids)))
        return ids

    def _track(self, matches, recent):
        t, c = self.t, self.config
        held = self.tracker.select_held(self.map, t, self.map.anchor_ids, recent)
        ids = held + [t]
        z, ctx = self.map.gather(ids, self.model.device)
        z[-1] = ctx.x0[-1] + self.last_correction.to(z.device, z.dtype)
        _sync(self.model.device)
        started = time.perf_counter()
        z = self.solver.solve(z, ctx, len(held), c.calls, self.map, ids, frame_id=t)
        R, C, K = _relative(self.solver.cameras(z, ctx), self.map.hw)
        _sync(self.model.device)
        self.times.append(1000 * (time.perf_counter() - started))

        scale = 1.0
        if len(held) > 1:
            Q = C[1:len(held)]
            Y = torch.stack([self.map.frames[fid].pose[:3, 3] for fid in held[1:]])
            scale = float((Q * Y).sum() / (Q * Q).sum().clamp_min(1e-12))
        pose = torch.eye(4, dtype=R.dtype)
        pose[:3, :3], pose[:3, 3] = R[-1], scale * C[-1]
        if self.map.frames[t].persistent:
            prediction = self.solver.decode(z[-1:], ctx.subset([-1]))
            depth = (scale * prediction['depth'][0, ..., 0].float()).cpu()
            confidence = prediction['depth_conf'][0].float().cpu()
            self.map.commit({t: dict(z=z[-1], pose=pose, intrinsics=K[-1],
                                     depth=depth, confidence=confidence, calls=c.calls)})
        else:
            depth = confidence = None
        self.arrival[t] = (pose.cpu(), K[-1].cpu(), depth, confidence)
        self.last_correction = (z[-1] - ctx.x0[-1]).detach().cpu()
        if self.map.frames[t].persistent:
            self.map.offload([t])
        else:
            self.map.remove_temporary(t)
        self.logs.append(dict(frame_id=t, held=held, active=[t], matches=matches,
                              match_coverage=len(self.tracker.graph.frame_to_tracks[t]) /
                              (ctx.x0.shape[1] - self.tracker.patch_start_idx),
                              calls=c.calls, view_updates=c.calls, scale=scale))
        return [t]

    def result(self):
        poses = np.stack([self.arrival[i][0].numpy() for i in range(self.t + 1)])
        intrinsics = np.stack([self.arrival[i][1].numpy() for i in range(self.t + 1)])
        blank = np.zeros(self.map.hw, dtype=np.float32)
        depth = np.stack([self.arrival[i][2] if self.arrival[i][2] is not None else blank
                          for i in range(self.t + 1)])
        confidence = np.stack([self.arrival[i][3] if self.arrival[i][3] is not None else blank
                               for i in range(self.t + 1)])
        dense_frame_mask = np.array([self.arrival[i][2] is not None for i in range(self.t + 1)])
        return StreamResult(poses, poses.copy(), intrinsics, depth, confidence, dense_frame_mask,
                            float(np.mean(self.times)) if self.times else 0.0)
