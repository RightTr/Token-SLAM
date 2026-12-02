"""The sole store for keyframe observations, neural states and geometry."""
from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class FrameKVCache:
    """Frozen-view features and global attention projections for one version."""
    version: object
    signature: tuple
    model_signature: tuple
    y: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor

@dataclass
class Frame:
    frame_id: int
    timestamp: float = 0.0
    image: Optional[torch.Tensor] = None
    x0: Optional[torch.Tensor] = None
    pos: Optional[torch.Tensor] = None
    z: Optional[torch.Tensor] = None
    descriptor: Optional[torch.Tensor] = None
    T_WC_arrival: Optional[torch.Tensor] = None
    depth_arrival: Optional[torch.Tensor] = None
    K_arrival: Optional[torch.Tensor] = None
    confidence_arrival: Optional[torch.Tensor] = None
    T_WC_last: Optional[torch.Tensor] = None
    T_WC_exit: Optional[torch.Tensor] = None
    T_WC: Optional[torch.Tensor] = None
    K: Optional[torch.Tensor] = None
    depth: Optional[torch.Tensor] = None
    confidence: Optional[torch.Tensor] = None
    kv_cache: Optional[FrameKVCache] = None
    state_version: int = 0
    geometry_version: Optional[int] = None
    update_count: int = 0
    residual: Optional[float] = None
    last_updated: Optional[int] = None

class KeyframeDatabase:
    def __init__(self):
        self.frames = {}
    def append(self, frame):
        if frame.frame_id in self.frames:
            raise ValueError(f'duplicate frame {frame.frame_id}')
        self.frames[frame.frame_id] = frame
    def __getitem__(self, frame_id):
        return self.frames[frame_id]
    def __len__(self):
        return len(self.frames)
    def get_frames(self, frame_ids):
        return [self.frames[i] for i in frame_ids]
    def update_state(self, frame_id, z, calls=0, current_frame_id=None):
        f = self[frame_id]
        f.z = z.detach().clone()
        f.kv_cache = None
        f.state_version += 1
        f.update_count += calls
        f.last_updated = current_frame_id
    def update_geometry(self, frame_id, geometry):
        f = self[frame_id]
        for key, value in geometry.items():
            if key not in ('T_WC', 'K', 'depth', 'confidence'):
                raise ValueError(f'unknown geometry {key}')
            setattr(f, key, value.detach().cpu().clone() if value is not None else None)
    def _move(self, ids, device):
        for f in self.get_frames(ids):
            for name in ('x0', 'pos', 'z'):
                value = getattr(f, name)
                if value is not None:
                    setattr(f, name, value.to(device))
    def move_to_cpu(self, ids):
        self._move(ids, 'cpu')
    def move_to_gpu(self, ids):
        self._move(ids, 'cuda')


class UniformKeyframeSelector:
    """Sample frames uniformly after anchor initialization."""
    def __init__(self, stride):
        if stride < 1:
            raise ValueError("keyframe stride must be positive")
        self.stride = stride
        self.last_id = None

    def should_insert(self, frame_id):
        return self.last_id is None or frame_id - self.last_id >= self.stride

    def commit(self, frame_id):
        self.last_id = frame_id
