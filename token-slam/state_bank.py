"""Retain selected upstream streaming states without changing its update rules."""
from pathlib import Path
import torch
from .frame import Frame


class _ObservedStates(dict):
    def __init__(self, bank, original):
        super().__init__(original)
        self.bank = bank

    def __setitem__(self, fid, state):
        super().__setitem__(fid, state)
        self.bank.on_state(fid, state)

    def pop(self, fid, *default):
        if fid in self:
            self.bank.on_evict(fid, self[fid])
        return super().pop(fid, *default)


class StreamingStateBank:
    """Live graph frames reference upstream states; evicted keyframes are retained on CPU."""
    def __init__(self):
        self.frames = {}
        self.solver = None

    def attach(self, solver):
        self.solver = solver
        solver.states = _ObservedStates(self, solver.states)

    def register(self, fid, frame=None):
        if fid not in self.frames:
            self.frames[fid] = frame if frame is not None else Frame(fid, timestamp=float(fid))
        return self.frames[fid]

    def on_state(self, fid, state):
        frame = self.frames.get(fid)
        if frame is None: return
        frame.z = state  # same tensor as the upstream live state
        frame.state_version += 1
        frame.update_count += self.solver.cfg.anchor_calls if self.solver.t == self.solver.cfg.anchors - 1 else self.solver.cfg.calls
        frame.last_updated = self.solver.t
        frame.kv_cache = None

    def on_evict(self, fid, state):
        frame = self.frames.get(fid)
        if frame is None: return
        frame.z = state.detach().cpu().clone()
        if frame.x0 is not None: frame.x0 = frame.x0.detach().cpu().clone()
        if frame.pos is not None: frame.pos = frame.pos.detach().cpu().clone()

    def observe(self, fid, answered, manager):
        solver = self.solver
        for k, graph_frame in list(manager.keyframes.frames.items()):
            if k not in self.frames:
                self.register(k, graph_frame)
                if k in solver.states:
                    self.on_state(k, solver.states[k])
            elif graph_frame is not self.frames[k]:
                frame = self.frames[k]
                if graph_frame.T_WC_arrival is not None:
                    frame.T_WC_arrival, frame.K_arrival = graph_frame.T_WC_arrival, graph_frame.K_arrival
                manager.keyframes.frames[k] = frame
        for k, frame in self.frames.items():
            if frame.x0 is None and k in solver.x0:
                frame.x0 = solver.x0[k]  # upstream encoding is immutable
                frame.pos = solver.pos[0]
        for k in answered:
            frame = self.frames.get(k)
            if frame is None: continue
            pose = torch.eye(4, dtype=solver.R[k].dtype)
            pose[:3, :3], pose[:3, 3] = solver.R[k], solver.C[k]
            frame.T_WC = pose.cpu().clone()
            frame.K = solver.K[k].cpu().clone()
            frame.depth = torch.from_numpy(solver.depths[k].copy())
            frame.confidence = torch.from_numpy(solver.confs[k].copy())
            frame.geometry_version = frame.state_version

    def save(self, path, graph):
        def cpu(value): return None if value is None else value.detach().cpu().clone()
        nodes = []
        for fid, f in sorted(self.frames.items()):
            nodes.append({'frame_id': fid, 'timestamp': f.timestamp, 'x0': cpu(f.x0), 'z': cpu(f.z),
                          'pos': cpu(f.pos), 'pose': cpu(f.T_WC), 'depth': cpu(f.depth),
                          'intrinsics': cpu(f.K), 'confidence': cpu(f.confidence),
                          'state_version': f.state_version, 'geometry_version': f.geometry_version,
                          'update_count': f.update_count, 'last_updated': f.last_updated, 'residual': f.residual})
        torch.save({'hw': self.solver.hw, 'refreshed': list(self.solver.refreshed), 'anchor_ids': list(range(self.solver.cfg.anchors)),
                    'graph_ids': list(graph.adjacency),
                    'edges': [(e.i, e.j, e.edge_type, e.score) for e in graph.edges.values()],
                    'nodes': nodes}, Path(path))
