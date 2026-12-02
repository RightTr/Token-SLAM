"""Configuration for the S4-compatible continuous window."""
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    device: str = 'cuda'
    anchors: int = 4
    anchor_calls: int = 16
    recent: int = 4
    memory: int = 16
    memory_stride: int = 16
    calls: int = 4
    refresh_check: int = 4
    refresh_tau: float = .02
    keyframe_stride: int = 3
    temporal_radius: int = 3

def load_config(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent.parent / 'config/base.yaml'
    with path.open() as f: data = yaml.safe_load(f) or {}
    return Config(**data)
