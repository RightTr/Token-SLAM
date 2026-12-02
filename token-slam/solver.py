"""Incremental Solv3R inference with persistent per-frame state."""
import time
import numpy as np
import torch
from solv3r.model import Context, autocast
from solv3r.streaming import StreamResult, _relative, _sync
from .scheduler import solve_adaptive_cached
from .cache import IncrementalKVCache


def _pose(rotation, center, scale):
    pose = torch.eye(4, dtype=rotation.dtype)
    pose[:3, :3], pose[:3, 3] = rotation, scale * center
    return pose


class GraphSolver:
    def __init__(self, model, keyframes, graph, config, depth=True, step_observer=None, adaptive=None,
                 incremental_cache=False, profile_cache=False):
        self.model, self.keyframes, self.graph, self.config = model, keyframes, graph, config
        self.depth = depth
        self.step_observer = step_observer
        if adaptive is not None and step_observer is not None:
            raise ValueError('residual observation and adaptive solving are separate experiments')
        if adaptive is not None and not config.solver.use_kv_cache:
            raise ValueError('adaptive solving requires the KV cache')
        self.adaptive = adaptive
        if incremental_cache and not config.solver.use_kv_cache:
            raise ValueError('incremental caching requires the KV cache')
        self.cache_bank = IncrementalKVCache(model, keyframes, profile_cache) if incremental_cache else None
        self.initialized = False
        self.cache = self.cache_key = None
        self.refreshed, self.ms, self.log = [], [], []
        self.timings = {'encoder_ms': 0., 'camera_decoder_ms': 0., 'depth_decoder_ms': 0.}
        self.hw = None
        self.last_valid_scale = 1.0
        if hasattr(model, 'requires_grad_'): model.requires_grad_(False)
        if hasattr(model, 'eval'): model.eval()
    @torch.no_grad()
    def encode(self, frame):
        _sync(self.model.device); started = time.perf_counter()
        ctx = self.model.encode(frame.image[None], reference_first=(frame.frame_id == 0))
        _sync(self.model.device); self.timings['encoder_ms'] += 1000 * (time.perf_counter() - started)
        if self.hw is not None and self.hw != (ctx.H, ctx.W):
            raise ValueError('all frames must have the same image size')
        self.hw = (ctx.H, ctx.W)
        frame.x0, frame.pos = ctx.x0[0].detach(), ctx.pos[0].detach()
        frame.image = None
    def build_context(self, frame_ids):
        if not frame_ids or frame_ids[0] != 0:
            raise ValueError('reference frame 0 must be first')
        frames = self.keyframes.get_frames(frame_ids)
        return Context(torch.stack([f.x0.to(self.model.device) for f in frames]),
                       torch.stack([f.pos.to(self.model.device) for f in frames]), *self.hw)
    def warm_start(self, z, ctx, frame_ids):
        initial = z.clone()
        for r, f in enumerate(self.keyframes.get_frames(frame_ids)):
            if f.z is not None: z[r] = f.z.to(device=z.device, dtype=z.dtype)
        t = frame_ids[-1]
        if self.config.solver.warm_start and len(self.keyframes) > self.config.solver.anchors:
            order = list(self.keyframes.frames)
            predecessor = order[order.index(t) - 1]
            if predecessor not in frame_ids:
                raise ValueError('warm start requires the previous keyframe in the window')
            prev = self.keyframes[predecessor].z
            if prev is not None and self.keyframes[t].z is None:
                z[-1] = initial[-1] + (prev.to(device=z.device, dtype=z.dtype) - initial[frame_ids.index(predecessor)])
        return z

    @torch.no_grad()
    def track(self, frame, previous=None):
        """Track one ordinary image against fixed keyframes without updating them."""
        if self.config.system.mode == 'uniform':
            ids = list(self.graph.adjacency)
            held_ids = list(dict.fromkeys(ids[:self.config.solver.anchors] + ids[-3:]))
        else:
            held_ids = list(range(self.config.solver.anchors)) + self.graph.memory + self.graph.recent
        held_ctx = self.build_context(held_ids)
        current_ctx = Context(frame.x0[None].to(self.model.device), frame.pos[None].to(self.model.device), *self.hw)
        ctx = Context.cat([held_ctx, current_ctx])
        z = self.model.start(ctx)
        for row, fid in enumerate(held_ids):
            z[row] = self.keyframes[fid].z.to(device=z.device, dtype=z.dtype)
        if self.config.solver.warm_start and previous is not None:
            previous_z, previous_x0 = previous
            z[-1] += previous_z.to(z.device, z.dtype) - previous_x0.to(z.device, z.dtype)
        with autocast():
            if self.config.solver.use_kv_cache:
                if self.cache_bank is not None:
                    versions = [self.keyframes[fid].state_version for fid in held_ids]
                    cache = self.cache_bank.assemble(held_ids, list(range(len(held_ids))), versions, z, ctx)
                else:
                    cache, _ = self._held_cache(held_ids, z, ctx)
                current = z[-1:]
                for _ in range(self.config.keyframe.tracking_calls):
                    current = self.model.step_cached(current, current_ctx, cache)
                z[-1:] = current
            else:
                for _ in range(self.config.keyframe.tracking_calls):
                    z[-1:] = self.model.step(z, ctx)[-1:]
                current = z[-1:]
        if not torch.isfinite(current).all():
            return None
        _sync(self.model.device); started = time.perf_counter()
        rotations, centers, K = _relative(self.model.decode_cameras(z, ctx), self.hw)
        _sync(self.model.device); self.timings['camera_decoder_ms'] += 1000 * (time.perf_counter() - started)
        scale, _ = self._aligned_scale(held_ids + [frame.frame_id], centers)
        pose = _pose(rotations[-1], centers[-1], scale)
        if not torch.isfinite(pose).all() or not torch.isfinite(K[-1]).all() or scale <= 0:
            return None
        return current[0].detach().clone(), pose, K[-1].clone()
    def check_refresh(self, z, ctx, held_ids, t):
        s = self.config.solver
        return bool(self.config.system.mode != 'uniform' and held_ids and s.refresh.enabled and t > s.anchors and
                    (t - s.anchors) % s.refresh.interval == 0 and
                    self.model.residual(z, ctx, rows=list(range(len(held_ids)))) > s.refresh.threshold)

    def _aligned_scale(self, ids, centers):
        """Align the current solve to fixed arrival poses, as in StreamingSolver."""
        overlap = [r for r, i in enumerate(ids)
                   if r > 0 and i != ids[-1] and self.keyframes[i].T_WC_arrival is not None]
        scale = 1.0
        if overlap:
            current = centers[overlap]
            arrival = torch.stack([self.keyframes[ids[r]].T_WC_arrival[:3, 3] for r in overlap])
            denominator = float((current * current).sum())
            scale = float((current * arrival).sum()) / denominator if denominator > 1e-12 else 1.0
        s = self.config.solver
        ratio = scale / self.last_valid_scale if self.last_valid_scale else float('inf')
        abnormal = not np.isfinite(scale) or scale <= 0 or ratio > s.max_scale_ratio or ratio < 1 / s.max_scale_ratio
        if abnormal and s.reject_abnormal_scale:
            scale = self.last_valid_scale
        elif not abnormal:
            self.last_valid_scale = scale
        return scale, abnormal

    def _held_cache(self, held_ids, z, ctx):
        key = tuple((i, self.keyframes[i].state_version) for i in held_ids)
        rebuilt = key != self.cache_key
        if rebuilt:
            rows = list(range(len(held_ids)))
            self.cache = self.model.cache(z[rows], ctx.subset(rows))
            self.cache_key = key
        return self.cache, int(rebuilt)

    @torch.no_grad()
    def solve(self, held_ids, active_ids, calls=None):
        ids = held_ids + active_ids
        if len(set(ids)) != len(ids): raise ValueError('window contains duplicate frames')
        t = ids[-1]
        s = self.config.solver
        calls = calls if calls is not None else (s.anchor_calls if not self.initialized else s.calls)
        _sync(self.model.device); start = time.time()
        ctx = self.build_context(ids)
        z = self.warm_start(self.model.start(ctx), ctx, ids)
        refresh = self.check_refresh(z, ctx, held_ids, t)
        update_calls = None
        cache_rebuilds = 0
        with autocast():
            if held_ids and not refresh and s.use_kv_cache:
                cache, built = None, 0
                build_cache = None
                if self.cache_bank is not None:
                    def build_cache(rows, state, context):
                        frame_ids = [ids[row] for row in rows]
                        versions = [self.keyframes[fid].state_version if row < len(held_ids)
                                    else ('pending', t, self.keyframes[fid].state_version)
                                    for fid, row in zip(frame_ids, rows)]
                        return self.cache_bank.assemble(frame_ids, rows, versions, state, context)
                else:
                    cache, built = self._held_cache(held_ids, z, ctx)
                if self.adaptive is not None:
                    z, counts, cache_rebuilds = solve_adaptive_cached(
                        self.model, z, ctx, len(held_ids), calls, initial_cache=cache,
                        cache_builder=build_cache, **self.adaptive)
                    cache_rebuilds += built
                    update_calls = {ids[row]: count for row, count in counts.items()}
                else:
                    if build_cache is not None:
                        cache = build_cache(list(range(len(held_ids))), z, ctx)
                    act = list(range(len(held_ids), len(ids)))
                    zq, ctx_act = z[act], ctx.subset(act)
                    for call in range(calls):
                        previous = zq
                        zq = self.model.step_cached(zq, ctx_act, cache)
                        if self.step_observer is not None:
                            self.step_observer(t, call + 1, active_ids, previous, zq, False)
                    z[act] = zq
                updated = active_ids
            else:
                for call in range(calls):
                    next_z = self.model.step(z, ctx)
                    if held_ids and not refresh:
                        next_z[:len(held_ids)] = z[:len(held_ids)]
                    if self.step_observer is not None:
                        self.step_observer(t, call + 1, ids if refresh or not held_ids else active_ids,
                                           z if refresh or not held_ids else z[len(held_ids):],
                                           next_z if refresh or not held_ids else next_z[len(held_ids):], refresh)
                    z = next_z
                updated = ids if refresh or not held_ids else active_ids
        _sync(self.model.device); started = time.perf_counter()
        pose_enc = self.model.decode_cameras(z, ctx)
        _sync(self.model.device); self.timings['camera_decoder_ms'] += 1000 * (time.perf_counter() - started)
        self.ms.append(1000 * (time.time() - start))
        self.refreshed.append(refresh)
        R, C, K = _relative(pose_enc, self.hw)
        scale, abnormal = self._aligned_scale(ids, C)
        answered = ids if not self.initialized else [t]
        # Decode geometry as one coherent solve snapshot for every updated row when enabled.
        for r, i in enumerate(ids):
            is_answer = i in answered
            update_geometry = is_answer or (i in updated and self.config.mapping.update_latest_geometry and t % self.config.mapping.depth_update_interval == 0)
            if not update_geometry: continue
            pose = _pose(R[r], C[r], scale)
            depth = conf = None
            if self.depth:
                _sync(self.model.device); started = time.perf_counter()
                with autocast(): p = self.model.decode(z[r:r+1], ctx.subset([r]))
                _sync(self.model.device); self.timings['depth_decoder_ms'] += 1000 * (time.perf_counter() - started)
                depth = (scale * p['depth'][0, ..., 0].float()).cpu()
                conf = p['depth_conf'][0].float().cpu()
            f = self.keyframes[i]
            if is_answer:
                f.T_WC_arrival, f.K_arrival = pose.clone(), K[r].clone()
                f.depth_arrival = depth.clone() if depth is not None else None
                f.confidence_arrival = conf.clone() if conf is not None else None
            self.keyframes.update_geometry(i, {'T_WC': pose, 'K': K[r], 'depth': depth, 'confidence': conf})
        for r, i in enumerate(ids):
            if i in updated:
                self.keyframes[i].T_WC_last = _pose(R[r], C[r], scale)
                self.keyframes.update_state(i, z[r], update_calls[i] if update_calls is not None else calls, t)
        if self.cache_bank is not None:
            # Temporary active/frozen entries have changed state; held entries survive.
            self.cache_bank.retain(i for i in held_ids if i not in updated)
        self.initialized = True
        previous_recent = list(self.graph.recent)
        self.graph.advance(t)
        for i in set(previous_recent) - set(self.graph.recent):
            self.keyframes[i].T_WC_exit = self.keyframes[i].T_WC_last.clone()
        if self.config.storage.offload_inactive:
            active_set = set(ids)
            self.keyframes.move_to_cpu([i for i in self.keyframes.frames if i not in active_set])
        self.log.append({'frame_id': t, 'held': len(held_ids), 'active': len(active_ids), 'calls': calls,
                         'refresh': refresh, 'scale': scale, 'scale_abnormal': abnormal,
                         'view_updates': sum(update_calls.values()) if update_calls is not None else len(updated) * calls,
                         'per_view_calls': ';'.join(f'{i}:{update_calls[i] if update_calls is not None else calls}' for i in updated),
                         'adaptive_cache_rebuilds': cache_rebuilds, 'solver_ms': self.ms[-1]})
        return answered
    def initialize(self, frame_ids):
        return self.solve([], frame_ids, self.config.solver.anchor_calls)
    def result(self):
        if not self.initialized: raise ValueError('not enough frames for initialization')
        fs = self.keyframes.get_frames(sorted(self.keyframes.frames))
        def stack(name): return np.stack([getattr(f, name).cpu().numpy() for f in fs])
        exit_poses = [f.T_WC_arrival if f.frame_id < self.config.solver.anchors else (f.T_WC_exit if f.T_WC_exit is not None else f.T_WC_last) for f in fs]
        return StreamResult(c2w=stack('T_WC_arrival'), c2w_exit=np.stack([p.cpu().numpy() for p in exit_poses]), intrinsics=stack('K_arrival'),
                            depth=stack('depth_arrival') if self.depth else None,
                            depth_conf=stack('confidence_arrival') if self.depth else None,
                            refreshed=self.refreshed, ms_per_frame=float(np.mean(self.ms[1:])) if len(self.ms)>1 else 0.)
