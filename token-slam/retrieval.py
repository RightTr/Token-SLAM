"""Cosine retrieval over pooled DINO patch tokens; candidates are unverified."""
import torch
import torch.nn.functional as F

class RetrievalDatabase:
    def __init__(self, patch_start_idx=5):
        self.descriptors = {}
        self.patch_start_idx = patch_start_idx
    def compute_descriptor(self, x0):
        patches = x0[self.patch_start_idx:]
        if not len(patches): raise ValueError('no patch tokens')
        return F.normalize(patches.float().mean(dim=0), dim=0).detach().cpu()
    def add(self, frame_id, descriptor):
        self.descriptors[frame_id] = descriptor.detach().float().cpu()
    def query(self, descriptor, top_k=3, exclude=()):
        ids = [i for i in self.descriptors if i not in exclude]
        if not ids or top_k <= 0: return []
        scores = torch.stack([self.descriptors[i] for i in ids]) @ descriptor.detach().float().cpu()
        order = torch.argsort(scores, descending=True)[:top_k].tolist()
        return [(ids[j], float(scores[j])) for j in order]
