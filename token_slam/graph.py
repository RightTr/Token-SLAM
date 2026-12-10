"""Pairwise patch observations and conflict-free multiview tracks."""

from collections import defaultdict


class ObservationGraph:
    def __init__(self):
        self.edges = {}
        self.tracks = {}
        self.frame_to_tracks = defaultdict(dict)
        self.covisibility = defaultdict(float)
        self.next_track_id = 0

    def add(self, edge):
        a, b = edge.source_id, edge.target_id
        accepted = []
        for source, target, confidence in zip(edge.source_patch.tolist(), edge.target_patch.tolist(),
                                              edge.confidence.tolist()):
            ta = self.frame_to_tracks[a].get(source)
            tb = self.frame_to_tracks[b].get(target)
            if ta is not None and tb is not None and ta != tb:
                left, right = self.tracks[ta], self.tracks[tb]
                if any(fid in left and left[fid] != patch for fid, patch in right.items()):
                    continue
                left.update(right)
                for fid, patch in right.items():
                    self.frame_to_tracks[fid][patch] = ta
                del self.tracks[tb]
            elif ta is None and tb is None:
                ta = self.next_track_id
                self.next_track_id += 1
                self.tracks[ta] = {}
            else:
                ta = ta if ta is not None else tb
                track = self.tracks[ta]
                if (a in track and track[a] != source) or (b in track and track[b] != target):
                    continue
            self.tracks[ta].update({a: source, b: target})
            self.frame_to_tracks[a][source] = ta
            self.frame_to_tracks[b][target] = ta
            accepted.append((source, target, confidence))
        self.edges[(a, b)] = accepted
        self.covisibility[tuple(sorted((a, b)))] += sum(confidence for _, _, confidence in accepted)
        return len(accepted)

    def shared_patches(self, source_id, target_id):
        target_tracks = set(self.frame_to_tracks[target_id].values())
        return {patch for patch, track in self.frame_to_tracks[source_id].items() if track in target_tracks}

    def state_dict(self):
        return {'edges': dict(self.edges), 'tracks': dict(self.tracks),
                'frame_to_tracks': dict(self.frame_to_tracks),
                'covisibility': dict(self.covisibility), 'next_track_id': self.next_track_id}

    @classmethod
    def from_state_dict(cls, state):
        graph = cls()
        graph.edges = state['edges']
        graph.tracks = state['tracks']
        graph.frame_to_tracks.update(state['frame_to_tracks'])
        graph.covisibility.update(state['covisibility'])
        graph.next_track_id = state['next_track_id']
        return graph
