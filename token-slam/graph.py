"""Edges select views, not attention masks or geometric factors."""
from dataclasses import dataclass, asdict
from collections import deque
from itertools import chain
import json

@dataclass
class Edge:
    i: int
    j: int
    edge_type: str = 'temporal'
    score: float = 1.0
    overlap: float = 0.0
    verified: bool = False

class FactorGraph:
    def __init__(self, keyframes, config):
        self.keyframes, self.config = keyframes, config
        self.edges, self.adjacency = {}, {}
        self.recent, self.memory = [], []
    def add_node(self, frame_id):
        if frame_id not in self.keyframes.frames:
            raise KeyError(frame_id)
        self.adjacency.setdefault(frame_id, set())
    def add_edge(self, i, j, edge_type='temporal', score=1.0):
        if i == j or i not in self.adjacency or j not in self.adjacency:
            raise ValueError('edge endpoints must be distinct existing nodes')
        key = tuple(sorted((i, j)))
        if key not in self.edges:
            self.edges[key] = Edge(*key, edge_type, float(score))
            self.adjacency[i].add(j); self.adjacency[j].add(i)
    def remove_edge(self, i, j):
        key = tuple(sorted((i, j)))
        if self.edges.pop(key, None) is not None:
            self.adjacency[i].remove(j); self.adjacency[j].remove(i)
    def get_neighbors(self, frame_id):
        return sorted(self.adjacency[frame_id])
    def add_temporal_edges(self, frame_id):
        previous = [i for i in self.adjacency if i != frame_id]
        radius = self.config.graph.temporal_radius
        for i in (previous[-radius:] if radius else []):
            self.add_edge(i, frame_id)
    def select_active(self, seed, count, fixed_ids=(0,)):
        """Expand from a seed through graph neighbors, excluding fixed anchors."""
        fixed = set(fixed_ids)
        if seed in fixed or seed not in self.adjacency:
            raise ValueError('seed must be an existing non-fixed keyframe')
        result, seen, queue = [], fixed | {seed}, deque([seed])
        while queue and len(result) < count:
            node = queue.popleft()
            result.append(node)
            for other in sorted(self.get_neighbors(node), key=lambda fid: (abs(fid - node), -fid)):
                if other not in seen:
                    seen.add(other); queue.append(other)
        return sorted(result)

    def select_held(self, active, fixed_ids=(0,), local=True):
        """Return all other nodes or the external graph boundary plus fixed anchors."""
        if not local:
            return [i for i in self.adjacency if i not in active]
        boundary = {j for i in active for j in self.get_neighbors(i)} - set(active)
        return sorted(boundary | set(fixed_ids))

    def add_retrieval_edges(self, frame_id, candidates):
        for i, score in candidates:
            self.add_edge(i, frame_id, 'retrieval', score)
    def select_window(self, frame_id):
        s, g = self.config.solver, self.config.graph
        anchors = list(self.adjacency)[:s.anchors]
        if len(self.adjacency) == s.anchors:
            return [], anchors
        if self.config.system.mode == 'uniform':
            active = [i for i in self.get_neighbors(frame_id) if i not in anchors] + [frame_id]
            boundary = sorted({j for i in active for j in self.get_neighbors(i)} - set(active) - set(anchors))
            held = anchors + boundary[-max(0, g.max_held - len(anchors)):] if g.max_held > len(anchors) else anchors
            return held, active
        if self.config.system.mode == 'temporal':
            return anchors + self.memory, self.recent + [frame_id]

        # Keep the real predecessor for warm start, then prefer retrieved neighbors.
        candidates = [i for i in self.get_neighbors(frame_id)
                      if i not in anchors and i not in self.recent and i != frame_id]
        candidates.sort(key=lambda i: self.edges[tuple(sorted((i, frame_id)))].score, reverse=True)
        active = ([frame_id - 1] if frame_id - 1 not in anchors else []) + [frame_id]
        for i in chain(candidates, reversed(self.recent)):
            if i not in active and len(active) < g.max_active:
                active.insert(-1, i)
        memory = [i for i in self.memory if i not in active]
        capacity = g.max_held - len(anchors)
        held = anchors + (memory[-capacity:] if capacity > 0 else [])
        return held, active
    def advance(self, frame_id):
        s = self.config.solver
        if len(self.adjacency) <= s.anchors:
            return
        self.recent.append(frame_id)
        if len(self.recent) > s.recent:
            f = self.recent.pop(0)
            if f % s.memory_stride == 0 and s.memory:
                self.memory.append(f)
                self.memory = self.memory[-s.memory:]
    @property
    def ii(self): return [i for i, _ in self.edges]
    @property
    def jj(self): return [j for _, j in self.edges]
    def get_unique_frame_ids(self): return sorted(self.adjacency)
    def export_graph(self, path):
        with open(path, 'w') as f:
            json.dump({'nodes': self.get_unique_frame_ids(), 'edges': [asdict(e) for e in self.edges.values()]}, f, indent=2)

# Backward compatibility for existing baseline clients.
FrameGraph = FactorGraph
