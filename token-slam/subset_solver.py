"""Offline graph-guided updates over persistent per-keyframe neural states."""
import torch
from solv3r.model import Context, autocast
from .frame import Frame, KeyframeDatabase
from .graph import FactorGraph


class GraphSubsetSolver:
    def __init__(self, model, ctx, config, node_ids=None, fixed_ids=None):
        self.model, self.hw = model, (ctx.H, ctx.W)
        self.db = KeyframeDatabase()
        self.graph = FactorGraph(self.db, config)
        ids = list(range(len(ctx.x0))) if node_ids is None else list(node_ids)
        if len(ids) != len(ctx.x0) or len(set(ids)) != len(ids) or not ids or ids[0] != 0:
            raise ValueError('node_ids must be unique, match context, and begin with reference 0')
        for row, fid in enumerate(ids):
            x0, pos = ctx.x0[row].detach().cpu().clone(), ctx.pos[row].detach().cpu().clone()
            self.db.append(Frame(fid, timestamp=float(fid), x0=x0, z=x0.clone(), pos=pos))
            self.graph.add_node(fid)
            self.graph.add_temporal_edges(fid)
        self.ids = list(self.db.frames)
        self.fixed_ids = set([0] if fixed_ids is None else fixed_ids)
        if 0 not in self.fixed_ids or not self.fixed_ids.issubset(self.ids):
            raise ValueError('fixed_ids must contain the reference and exist in the graph')
        self.last_residual = {}

    @classmethod
    def load(cls, model, path, config):
        """Restore a saved graph state, including exact hidden states and versions."""
        data = torch.load(path, map_location='cpu', weights_only=True)
        nodes = data['nodes']
        ctx = Context(torch.stack([node['x0'] for node in nodes]),
                      torch.stack([node['pos'] for node in nodes]), *data['hw'])
        solver = cls(model, ctx, config, [node['frame_id'] for node in nodes], data.get('fixed_ids', data.get('anchor_ids', [0])))
        if 'edges' in data:
            solver.graph.edges.clear()
            solver.graph.adjacency = {fid: set() for fid in solver.ids}
            for i, j, edge_type, score in data['edges']:
                solver.graph.add_edge(i, j, edge_type, score)
        for node in nodes:
            frame = solver.db[node['frame_id']]
            frame.timestamp = node.get('timestamp', float(frame.frame_id))
            frame.z = node['z'].clone()
            frame.state_version, frame.update_count = node['state_version'], node['update_count']
            frame.residual = node['residual']
            frame.T_WC, frame.K, frame.depth = node['pose'], node['intrinsics'], node['depth']
            frame.confidence = node.get('confidence')
            frame.geometry_version = node.get('geometry_version')
            frame.last_updated = node.get('last_updated')
        return solver

    def save(self, path):
        """Persist the current node states, geometry versions, anchors, and graph edges."""
        nodes = []
        for fid in self.ids:
            f = self.db[fid]
            nodes.append({'frame_id': fid, 'timestamp': f.timestamp, 'x0': f.x0, 'z': f.z,
                          'pos': f.pos, 'pose': f.T_WC, 'depth': f.depth, 'intrinsics': f.K,
                          'confidence': f.confidence, 'state_version': f.state_version,
                          'geometry_version': f.geometry_version, 'update_count': f.update_count,
                          'last_updated': f.last_updated, 'residual': f.residual})
        edges = [(e.i, e.j, e.edge_type, e.score) for e in self.graph.edges.values()]
        torch.save({'hw': self.hw, 'fixed_ids': sorted(self.fixed_ids), 'edges': edges, 'nodes': nodes}, path)

    def gather(self, ids):
        frames = self.db.get_frames(ids)
        device = self.model.device
        ctx = Context(torch.stack([f.x0 for f in frames]).to(device),
                      torch.stack([f.pos for f in frames]).to(device), *self.hw)
        z = torch.stack([f.z for f in frames]).to(device)
        return z, ctx

    @torch.no_grad()
    def update(self, active, held, calls):
        active, held = list(active), list(held)
        if calls < 1 or not active or not held or len(set(active)) != len(active) or len(set(held)) != len(held):
            raise ValueError('calls must be positive and node lists nonempty and unique')
        if set(active) & set(held) or set(active) & self.fixed_ids or not self.fixed_ids.issubset(held):
            raise ValueError('active and held must be disjoint and all fixed anchors held')
        if not (set(active) | set(held)).issubset(self.ids):
            raise ValueError('subset contains unknown node IDs')
        za, ca = self.gather(active)
        zh, ch = self.gather(held)
        old = za.float().clone()
        with autocast():
            cache = self.model.cache(zh, ch)
            for _ in range(calls):
                za = self.model.step_cached(za, ca, cache)
        residual = (za.float() - old).flatten(1).norm(dim=1) / old.flatten(1).norm(dim=1).clamp_min(1e-9)
        if not torch.isfinite(za).all():
            raise RuntimeError('non-finite subset state; no states committed')
        for fid, state, r in zip(active, za, residual.tolist()):
            self.db.update_state(fid, state.cpu(), calls)
            self.db[fid].residual = float(r)
            self.last_residual[fid] = float(r)
        return self.last_residual.copy()

    def solve(self, active_ids, held_ids, calls=4):
        return self.update(active_ids, held_ids, calls)

    @torch.no_grad()
    def update_all(self, calls):
        z, ctx = self.gather(self.ids)
        old = z.float().clone()
        with autocast():
            for _ in range(calls): z = self.model.step(z, ctx)
        if not torch.isfinite(z).all(): raise RuntimeError('non-finite full state')
        residual = (z.float() - old).flatten(1).norm(dim=1) / old.flatten(1).norm(dim=1).clamp_min(1e-9)
        for fid, state, r in zip(self.ids, z, residual.tolist()):
            self.db.update_state(fid, state.cpu(), calls)
            self.db[fid].residual = float(r)

    @torch.no_grad()
    def decode(self):
        from solv3r.streaming import _relative
        import numpy as np
        z, ctx = self.gather(self.ids)
        R, C, K = _relative(self.model.decode_cameras(z, ctx), self.hw)
        poses = torch.eye(4, dtype=R.dtype).repeat(len(self.ids), 1, 1)
        poses[:, :3, :3], poses[:, :3, 3] = R, C
        depths, confidences = [], []
        for row, i in enumerate(self.ids):
            with autocast(): output = self.model.decode(z[row:row+1], ctx.subset([row]))
            depths.append(output['depth'][0, ..., 0].float().cpu().numpy())
            confidences.append(output['depth_conf'][0].float().cpu().numpy())
        for row, i in enumerate(self.ids):
            f = self.db[i]
            f.T_WC, f.K = poses[row].clone(), K[row].clone()
            f.depth = torch.from_numpy(depths[row]); f.confidence = torch.from_numpy(confidences[row])
            f.geometry_version = f.state_version
        return poses.numpy(), K.numpy(), np.stack(depths), np.stack(confidences)
