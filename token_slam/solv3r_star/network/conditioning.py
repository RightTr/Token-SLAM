"""Zero-initialized spatial modulation from historical decoder projections."""
from __future__ import annotations

from torch import nn


class SpatialCondition(nn.Module):
    def __init__(self, cond_dim=384, hidden_dim=256, dim=768):
        super().__init__()
        self.geometry = nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, hidden_dim))
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 4 * dim))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, condition):
        return self.output(self.geometry(condition)).chunk(4, dim=-1)
