"""S4 continuous streaming with a single owned state map."""
import time
from dataclasses import dataclass, field
import numpy as np
import torch
from .map import Keyframe, TokenMap
from .solver import TokenSolver, _relative


@dataclass
class StreamResult:
    c2w: np.ndarray
    c2w_exit: np.ndarray
    intrinsics: np.ndarray
    depth: np.ndarray | None = None
    depth_conf: np.ndarray | None = None
    refreshed: list = field(default_factory=list)
    ms_per_frame: float = 0.0


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class TokenSLAM:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.solver = TokenSolver(model)
        self.map = None
        self.t = -1
        self.recent, self.memory = [], []
        self.arrival, self.exit = {}, {}
        self.refreshed, self.logs, self.times = [], [], []
        self.latest_keyframes = []

    @torch.no_grad()
    def push(self, image, timestamp=None):
        self.t += 1
        t, c = self.t, self.config
        ctx1 = self.solver.encode(image, reference=t == 0)
        if self.map is None: self.map = TokenMap((ctx1.H, ctx1.W))
        if self.map.hw != (ctx1.H, ctx1.W): raise ValueError('image dimensions changed')
        persistent = t < c.anchors or t % c.keyframe_stride == 0
        frame = Keyframe(t, float(t if timestamp is None else timestamp), ctx1.x0[0].detach(), ctx1.pos[0].detach(), persistent=persistent)
        self.map.insert(frame)
        if persistent:
            for previous in self.latest_keyframes[-c.temporal_radius:] if c.temporal_radius else []:
                self.map.edges.add((previous, t))
            self.latest_keyframes.append(t)
        if t < c.anchors - 1: return []
        _sync(self.model.device); started = time.perf_counter()
        if t == c.anchors - 1:
            self.map.anchor_ids = list(range(c.anchors)); held, active = [], list(range(c.anchors))
        else:
            held = list(range(c.anchors)) + self.memory
            active = self.recent + [t]
        ids = held + active
        z, ctx = self.map.gather(ids, self.model.device)
        initial = self.model.start(ctx)
        if t >= c.anchors:
            row = ids.index(t-1)
            z[-1] = initial[-1] + (self.map.frames[t-1].z.to(z.device, z.dtype) - initial[row])
        refresh = bool(held and t > c.anchors and (t-c.anchors) % c.refresh_check == 0 and
                       self.solver.residual(z, ctx, rows=list(range(len(held)))) > c.refresh_tau)
        calls = c.anchor_calls if t == c.anchors-1 else c.calls
        z = self.solver.solve(z, ctx, len(held), calls, self.map, ids, refresh, t)
        pose_enc = self.solver.cameras(z, ctx)
        _sync(self.model.device)
        self.times.append(1000 * (time.perf_counter()-started))
        self.refreshed.append(refresh)
        R, C, K = _relative(pose_enc, self.map.hw)
        overlap = [r for r, fid in enumerate(ids) if r > 0 and fid != t and fid in self.arrival]
        scale = 1.0
        if overlap:
            Q = C[overlap]
            Y = torch.stack([self.arrival[ids[r]][0][:3, 3] for r in overlap])
            den = float((Q*Q).sum())
            scale = float((Q*Y).sum()) / den if den > 1e-12 else 1.0
        answered = list(range(c.anchors)) if t == c.anchors-1 else [t]
        first_updated = 0 if refresh or not held else len(held)
        updated = ids[first_updated:]
        proposals = {}
        for row, fid in enumerate(updated, start=first_updated):
            pose = torch.eye(4, dtype=R.dtype); pose[:3,:3] = R[row]; pose[:3,3] = scale*C[row]
            prediction = self.solver.decode(z[row:row+1], ctx.subset([row]))
            depth = (scale * prediction['depth'][0,...,0].float()).cpu()
            confidence = prediction['depth_conf'][0].float().cpu()
            proposals[fid] = {'z': z[row], 'pose': pose, 'intrinsics': K[row],
                              'depth': depth, 'confidence': confidence, 'calls': calls}
        self.map.commit(proposals)
        for fid in answered:
            f = self.map.frames[fid]
            self.arrival[fid] = (f.pose.clone(), f.intrinsics.clone(), f.depth.numpy().copy(), f.confidence.numpy().copy())
        if t >= c.anchors:
            self.recent.append(t)
            if len(self.recent) > c.recent:
                old = self.recent.pop(0)
                self.exit[old] = self.map.frames[old].pose.clone()
                if old % c.memory_stride == 0:
                    self.memory.append(old)
                    if len(self.memory) > c.memory:
                        expired = self.memory.pop(0); self.map.remove_temporary(expired)
                else:
                    self.map.remove_temporary(old)
        self.logs.append({'frame_id': t, 'held': held.copy(), 'active': active.copy(), 'refresh': refresh,
                          'calls': calls, 'view_updates': calls * len(updated), 'scale': scale})
        return answered

    def result(self):
        if len(self.arrival) < self.config.anchors: raise ValueError('not enough frames')
        poses = np.stack([self.arrival[i][0].numpy() for i in range(self.t+1)])
        exits = []
        for i in range(self.t+1):
            if i < self.config.anchors: exits.append(self.arrival[i][0].numpy())
            elif i in self.exit: exits.append(self.exit[i].numpy())
            else: exits.append(self.map.frames[i].pose.numpy())
        return StreamResult(c2w=poses, c2w_exit=np.stack(exits),
                            intrinsics=np.stack([self.arrival[i][1].numpy() for i in range(self.t+1)]),
                            depth=np.stack([self.arrival[i][2] for i in range(self.t+1)]),
                            depth_conf=np.stack([self.arrival[i][3] for i in range(self.t+1)]),
                            refreshed=self.refreshed, ms_per_frame=float(np.mean(self.times[1:])) if len(self.times)>1 else 0.)
