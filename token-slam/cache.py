"""Optional per-view KV cache with exact held-set RMS recomputation."""
from collections import OrderedDict
import time
import torch
from solv3r.network.block import _attn_kv
from .frame import FrameKVCache


def _build_view_cache(block, z, ctx, record=None):
    """Extract the upstream block's per-view frame output and global KV."""
    if record is not None: record('frame_start')
    y = block._frame(z, ctx.x0, ctx.pos)
    if record is not None: record('frame_end')
    views, tokens, channels = y.shape
    k, v = _attn_kv(block.global_attn.attn, block.global_attn.norm1(y.reshape(1, views * tokens, channels)))
    if record is not None: record('projection_end')
    return y, k, v


def _merge_view_cache(block, entries, record=None):
    """Recompute the upstream held-only global RMS for the selected views."""
    if not entries: raise ValueError('at least one held view is required')
    if record is not None: record('assembly_start')
    y = torch.cat([entry.y for entry in entries], dim=0)
    k = torch.cat([entry.k for entry in entries], dim=2)
    v = torch.cat([entry.v for entry in entries], dim=2)
    views, tokens, channels = y.shape
    if record is not None: record('global_start')
    sum_sq = block.global_attn(y.reshape(1, views * tokens, channels), block.g_global).float().pow(2).sum()
    if record is not None: record('global_end')
    return {'k': k, 'v': v, 'sum_sq': sum_sq, 'numel': y.numel()}


class IncrementalKVCache:
    """Reuse frozen per-view frame features; keep only entries needed by the window.

    The caller must supply a new version whenever the state changes, including
    temporarily frozen rows whose states have not yet been committed to frames.
    """
    def __init__(self, model, keyframes, profile=False):
        self.model, self.keyframes = model, keyframes
        self.cached_ids = set()
        self.assembled = OrderedDict()
        self.signature = None
        self.profile = profile
        self.events = []
        self.hits = self.misses = self.assemblies = 0

    def _model_signature(self, z, ctx):
        block = self.model.net.block
        weights = tuple((id(p), p._version, p.device, p.dtype) for p in block.parameters())
        buffers = tuple((id(b), b._version, b.device, b.dtype) for b in block.buffers())
        device = z.device.type
        enabled = torch.is_autocast_enabled(device)
        precision = torch.get_autocast_dtype(device) if enabled else None
        return (weights, buffers, z.device, z.dtype, z.shape[1:], ctx.H, ctx.W, enabled, precision,
                block.training)

    def _frame_signature(self, frame_id):
        frame = self.keyframes[frame_id]
        return tuple((id(t), t.data_ptr(), t._version, t.device, t.dtype, tuple(t.shape))
                     for t in (frame.x0, frame.pos))

    def _record(self, label):
        if self.model.device.type == 'cuda':
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append((label, event))
        else:
            self.events.append((label, time.perf_counter()))

    @torch.no_grad()
    def assemble(self, ids, rows, versions, z, ctx):
        if not ids or len(ids) != len(rows) or len(ids) != len(versions) or len(set(ids)) != len(ids):
            raise ValueError('held ids, rows and versions must be nonempty and unique')
        signature = self._model_signature(z, ctx)
        if signature != self.signature:
            for fid in self.cached_ids:
                self.keyframes[fid].kv_cache = None
            self.cached_ids.clear()
            self.assembled.clear()
            self.signature = signature
        signatures = [self._frame_signature(fid) for fid in ids]
        cache_key = tuple(zip(ids, versions, signatures))
        if cache_key in self.assembled:
            self.hits += len(ids)
            self.assembled.move_to_end(cache_key)
            return self.assembled[cache_key]
        missing = []
        for fid, row, version, frame_sig in zip(ids, rows, versions, signatures):
            entry = self.keyframes[fid].kv_cache
            if entry is None or entry.version != version or entry.signature != frame_sig or entry.model_signature != signature:
                missing.append((fid, row, version, frame_sig))
                self.misses += 1
            else:
                self.hits += 1
        recorder = self._record if self.profile else None
        block = self.model.net.block
        if missing:
            indices = [item[1] for item in missing]
            sub = ctx.subset(indices)
            y, k, v = _build_view_cache(block, z[indices], sub, record=recorder)
            tokens = y.shape[1]
            for index, (fid, _, version, frame_sig) in enumerate(missing):
                sl = slice(index * tokens, (index + 1) * tokens)
                # Clones prevent one retained view from holding an entire old batch's storage.
                self.keyframes[fid].kv_cache = FrameKVCache(version, frame_sig, signature, y[index:index + 1].clone(),
                                                            k[:, :, sl].clone(), v[:, :, sl].clone())
        self.cached_ids.update(ids)
        self.assemblies += 1
        cache = _merge_view_cache(block, [self.keyframes[fid].kv_cache for fid in ids], record=recorder)
        self.assembled[cache_key] = cache
        while len(self.assembled) > 2:
            self.assembled.popitem(last=False)
        return cache

    def retain(self, frame_ids):
        keep = set(frame_ids)
        for fid in self.cached_ids - keep:
            self.keyframes[fid].kv_cache = None
        self.cached_ids.intersection_update(keep)
        self.assembled = OrderedDict((key, value) for key, value in self.assembled.items()
                                     if all(fid in keep for fid, _, _ in key))

    def invalidate(self, frame_id):
        self.keyframes[frame_id].kv_cache = None
        self.cached_ids.discard(frame_id)
        self.assembled = OrderedDict((key, value) for key, value in self.assembled.items()
                                     if all(fid != frame_id for fid, _, _ in key))

    def stats(self):
        if not self.profile:
            return {'hits': self.hits, 'misses': self.misses, 'assemblies': self.assemblies}
        if self.events and self.model.device.type == 'cuda':
            torch.cuda.synchronize(self.model.device)
        totals = {'frame_attention_ms': 0., 'kv_projection_ms': 0.,
                  'assembly_ms': 0., 'held_global_attention_ms': 0.}
        pairs = {'frame_start': ('frame_end', 'frame_attention_ms'),
                 'frame_end': ('projection_end', 'kv_projection_ms'),
                 'assembly_start': ('global_start', 'assembly_ms'),
                 'global_start': ('global_end', 'held_global_attention_ms')}
        for (label, start), (next_label, end) in zip(self.events, self.events[1:]):
            if label in pairs and pairs[label][0] == next_label:
                ms = start.elapsed_time(end) if self.model.device.type == 'cuda' else (end - start) * 1000
                totals[pairs[label][1]] += ms
        return {**totals, 'hits': self.hits, 'misses': self.misses, 'assemblies': self.assemblies}
