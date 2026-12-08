"""Graph operators over the skeleton: GCN propagation and GIN message passing."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_adjacency(parents, self_loops=True):
    """Build a symmetric adjacency and its normalised form.

    Returns:
        adj:     (V, V)  symmetric adjacency, optionally with self loops
        adj_norm:(V, V)  D^-1/2 (A + I) D^-1/2
    """
    v = len(parents)
    adj = torch.zeros(v, v)
    for j, p in enumerate(parents):
        if p >= 0:
            adj[j, p] = 1.0
            adj[p, j] = 1.0

    a = adj + torch.eye(v) if self_loops else adj
    deg = a.sum(-1).clamp(min=1.0)
    d = deg.pow(-0.5)
    adj_norm = d.unsqueeze(-1) * a * d.unsqueeze(0)
    return adj, adj_norm


class GCNLayer(nn.Module):
    """Symmetric-normalised graph convolution."""

    def __init__(self, cin, cout, bias=True):
        super().__init__()
        self.lin = nn.Linear(cin, cout, bias=bias)

    def forward(self, x, adj_norm):
        return self.lin(torch.einsum("vw,bwc->bvc", adj_norm, x))


class GINLayer(nn.Module):
    """GIN-style update: aggregate neighbours, then MLP on self plus aggregate."""

    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, adj):
        # adj includes self loops, so subtract x to leave neighbour mass only.
        neighbour = torch.einsum("vw,bwc->bvc", adj, x) - x
        out = self.mlp((1.0 + self.eps) * x + neighbour)
        return self.norm(x + out)


class GraphEncoder(nn.Module):
    """Encodes per-joint features while respecting bone connectivity."""

    def __init__(self, cin, dim, layers=3):
        super().__init__()
        self.inp = nn.Linear(cin, dim)
        self.gcn = GCNLayer(dim, dim)
        self.gins = nn.ModuleList([GINLayer(dim) for _ in range(layers)])

    def forward(self, x, adj, adj_norm):
        h = F.relu(self.inp(x))
        h = F.relu(self.gcn(h, adj_norm))
        for layer in self.gins:
            h = F.relu(layer(h, adj))
        return h
