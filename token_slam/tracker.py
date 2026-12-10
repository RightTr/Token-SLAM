"""Graph-selected full-view KV context for one-frame tracking."""

from .association import match_patches
from .graph import ObservationGraph


class GraphTracker:
    def __init__(self, model, config):
        self.graph = ObservationGraph()
        self.patch_start_idx = model.net.patch_start_idx
        self.config = config

    def observe(self, token_map, frame_id, candidates):
        frame = token_map.frames[frame_id]
        matches = 0
        for candidate_id in candidates:
            other = token_map.frames[candidate_id]
            edge = match_patches(frame_id, candidate_id, frame.x0, other.x0,
                                 self.patch_start_idx, self.config.min_similarity, self.config.min_margin)
            accepted = self.graph.add(edge)
            matches += accepted
            if frame.persistent and accepted:
                token_map.edges.add(tuple(sorted((candidate_id, frame_id))))
        return matches

    def select_held(self, token_map, frame_id, anchors, recent):
        limit = self.config.max_held_views
        held = list(dict.fromkeys(anchors + recent))[:limit]
        covered = set().union(*(self.graph.shared_patches(frame_id, fid) for fid in held))
        candidates = {fid for fid, frame in token_map.frames.items()
                      if frame.persistent and fid != frame_id and fid not in held}
        for _ in range(min(self.config.graph_views, limit - len(held))):
            gains = {fid: self.graph.shared_patches(frame_id, fid) - covered for fid in candidates}
            fid = max(gains, key=lambda i: (len(gains[i]), -i), default=None)
            if fid is None or not gains[fid]:
                break
            held.append(fid)
            covered.update(gains[fid])
            candidates.remove(fid)
        return held
