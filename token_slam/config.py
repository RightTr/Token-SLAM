"""Configuration for graph-guided Token-SLAM."""
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    device: str = 'cuda'
    anchors: int = 4
    anchor_calls: int = 16
    recent: int = 4
    calls: int = 4
    keyframe_stride: int = 3
    max_candidate_views: int = 4
    max_held_views: int = 16
    graph_views: int = 8
    min_similarity: float = 0.7
    min_margin: float = 0.03

def load_config(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent.parent / 'config/base.yaml'
    with path.open() as f: data = yaml.safe_load(f) or {}
    return Config(**data)
