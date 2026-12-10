"""Single owner of observations, neural states and versioned map geometry."""
from dataclasses import dataclass
from pathlib import Path
import torch
from token_slam.solv3r_star.model import Context


@dataclass
class Keyframe:
    id: int
    timestamp: float
    x0: torch.Tensor
    pos: torch.Tensor
    z: torch.Tensor | None = None
    pose: torch.Tensor | None = None
    intrinsics: torch.Tensor | None = None
    depth: torch.Tensor | None = None
    confidence: torch.Tensor | None = None
    version: int = 0
    geometry_version: int | None = None
    update_count: int = 0
    persistent: bool = False

    @property
    def geometry_valid(self):
        return (self.geometry_version is not None and self.geometry_version == self.version
                and all(value is not None for value in
                        (self.pose, self.intrinsics, self.depth, self.confidence)))


class TokenMap:
    def __init__(self, hw):
        self.hw = tuple(hw)
        self.frames = {}
        self.edges = set()
        self.anchor_ids = []

    def insert(self, frame):
        if frame.id in self.frames: raise ValueError(f'duplicate frame {frame.id}')
        self.frames[frame.id] = frame

    def gather(self, ids, device):
        fs = [self.frames[i] for i in ids]
        context = Context(torch.stack([f.x0.to(device) for f in fs]),
                          torch.stack([f.pos.to(device) for f in fs]), *self.hw)
        z = torch.stack([(f.z if f.z is not None else f.x0).to(device) for f in fs])
        return z, context

    def commit(self, proposals):
        """Validate the entire update before changing any node."""
        prepared = {}
        for fid, update in proposals.items():
            frame = self.frames[fid]
            values = {name: update[name] for name in ('z', 'pose', 'intrinsics', 'depth', 'confidence')}
            if any(not torch.isfinite(t).all().item() for t in values.values()):
                raise ValueError('all state and geometry must be finite tensors')
            if values['z'].shape != frame.x0.shape or values['pose'].shape != (4, 4) or values['intrinsics'].shape != (3, 3) or tuple(values['depth'].shape) != self.hw or tuple(values['confidence'].shape) != self.hw:
                raise ValueError('inconsistent state or geometry shape')
            prepared[fid] = {k: (v.detach().clone() if k == 'z' else v.detach().cpu().clone())
                             for k, v in values.items()}
        for fid, values in prepared.items():
            f = self.frames[fid]
            f.z = values['z']
            f.pose, f.intrinsics = values['pose'], values['intrinsics']
            f.depth, f.confidence = values['depth'], values['confidence']
            f.version += 1; f.geometry_version = f.version
            f.update_count += proposals[fid]['calls']

    def geometry(self, fid):
        f = self.frames[fid]
        if not f.geometry_valid: raise ValueError(f'geometry for {fid} is missing or stale')
        return f.pose, f.intrinsics, f.depth, f.confidence

    def commit_geometry(self, proposals):
        """Attach re-decoded legacy geometry only to the state version used to decode it."""
        prepared = {}
        for fid, values in proposals.items():
            f = self.frames[fid]
            if values['version'] != f.version or f.z is None:
                raise ValueError('state changed or is missing during geometry decoding')
            geometry = {k: values[k] for k in ('pose', 'intrinsics', 'depth', 'confidence')}
            shapes = {'pose': (4, 4), 'intrinsics': (3, 3), 'depth': self.hw, 'confidence': self.hw}
            for k, value in geometry.items():
                if tuple(value.shape) != tuple(shapes[k]) or not torch.isfinite(value).all().item():
                    raise ValueError('invalid re-decoded geometry')
            prepared[fid] = {k: value.detach().cpu().clone() for k, value in geometry.items()}
        for fid, geometry in prepared.items():
            f = self.frames[fid]
            for k, value in geometry.items(): setattr(f, k, value)
            f.geometry_version = f.version

    def offload(self, ids):
        for fid in ids:
            f = self.frames[fid]
            for name in ('x0', 'pos', 'z'):
                value = getattr(f, name)
                if value is not None: setattr(f, name, value.cpu())

    def remove_temporary(self, fid):
        if not self.frames[fid].persistent: del self.frames[fid]
        else: self.offload([fid])

    def save(self, path):
        """Persist keyframes with their state and geometry versions."""
        def cpu(value): return None if value is None else value.detach().cpu().clone()
        nodes = []
        for f in self.frames.values():
            if not f.persistent: continue
            nodes.append({'frame_id': f.id, 'timestamp': f.timestamp, 'x0': cpu(f.x0),
                          'pos': cpu(f.pos), 'z': cpu(f.z), 'pose': cpu(f.pose),
                          'intrinsics': cpu(f.intrinsics), 'depth': cpu(f.depth),
                          'confidence': cpu(f.confidence), 'state_version': f.version,
                          'geometry_version': f.geometry_version, 'update_count': f.update_count})
        torch.save({'hw': self.hw, 'nodes': nodes, 'anchor_ids': self.anchor_ids,
                    'graph_ids': [n['frame_id'] for n in nodes], 'edges': sorted(self.edges)}, Path(path))

    @classmethod
    def load_legacy(cls, path):
        """Import state_bank.pt or states.pt without treating stale geometry as current."""
        data = torch.load(Path(path), map_location='cpu', weights_only=True)
        result = cls(data['hw'])
        result.anchor_ids = list(data.get('anchor_ids', data.get('fixed_ids', [0])))
        graph_ids = set(data.get('graph_ids', [n['frame_id'] for n in data['nodes']]))
        for n in data['nodes']:
            frame = Keyframe(id=n['frame_id'], timestamp=n.get('timestamp', float(n['frame_id'])),
                             x0=n['x0'].clone(), pos=n['pos'].clone(),
                             z=None if n.get('z') is None else n['z'].clone(),
                             pose=n.get('pose'), intrinsics=n.get('intrinsics'), depth=n.get('depth'),
                             confidence=n.get('confidence'), version=n.get('state_version', 0),
                             geometry_version=n.get('geometry_version'),
                             update_count=n.get('update_count', 0),
                             persistent=n['frame_id'] in graph_ids or n['frame_id'] in result.anchor_ids)
            result.insert(frame)
        result.edges = {tuple(sorted((e[0], e[1]))) for e in data.get('edges', [])}
        return result
