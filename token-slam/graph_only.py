"""Passive keyframe bookkeeping for the upstream StreamingSolver."""
import time
import torch
from solv3r import StreamingSolver, load_images
from .frame import Frame, KeyframeDatabase, UniformKeyframeSelector
from .graph import FactorGraph


class GraphOnlyManager:
    """Record nodes and temporal edges without influencing solver inputs or state."""
    def __init__(self, stride, config):
        self.selector = UniformKeyframeSelector(stride)
        self.keyframes = KeyframeDatabase()
        self.graph = FactorGraph(self.keyframes, config)

    def observe(self, frame_id, answered, solver):
        if self.selector.should_insert(frame_id):
            self.keyframes.append(Frame(frame_id, timestamp=float(frame_id)))
            self.graph.add_node(frame_id)
            self.graph.add_temporal_edges(frame_id)
            self.selector.commit(frame_id)
        # The upstream solver answers all anchors together; fill any selected
        # anchor only after it has actually been solved.
        for fid in answered:
            if fid in self.keyframes.frames:
                f = self.keyframes[fid]
                pose = torch.eye(4, dtype=solver.R[fid].dtype)
                pose[:3, :3] = solver.R[fid]
                pose[:3, 3] = solver.C[fid]
                f.T_WC_arrival = pose.cpu().clone()
                f.K_arrival = solver.K[fid].cpu().clone()


def run_graph_only(model, paths, size, stride, config, preset='S4', progress=None, state_bank=None):
    """Run upstream streaming on every image and observe its completed outputs."""
    solver = StreamingSolver(model, preset, depth=True)
    manager = GraphOnlyManager(stride, config)
    if state_bank is not None:
        state_bank.attach(solver)
    graph_seconds = 0.0
    for i, path in enumerate(paths):
        if state_bank is not None and i < solver.cfg.anchors:
            state_bank.register(i)
        answered = solver.push(load_images([path], size)[0])
        start = time.perf_counter()
        manager.observe(i, answered, solver)
        if state_bank is not None:
            state_bank.observe(i, answered, manager)
        graph_seconds += time.perf_counter() - start
        if progress is not None:
            progress(i)
    return solver.result(), manager, graph_seconds
