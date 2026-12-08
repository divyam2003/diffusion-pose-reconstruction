"""Conditioned graph denoiser: predicts the noise added to a 3D pose."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gcn import GCNLayer, GINLayer, GraphEncoder


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class GraphDenoiser(nn.Module):
    """Denoises 3D joint coordinates, conditioned on 2D keypoints.

    The 2D input is encoded once by a graph encoder so the skeleton structure
    informs the conditioning, then every denoising step runs graph message
    passing over the joints. Joints are never treated as independent.
    """

    def __init__(self, n_joints=17, dim=128, layers=3, t_dim=64):
        super().__init__()
        self.time = SinusoidalTimeEmbedding(t_dim)
        self.cond_encoder = GraphEncoder(2, dim, layers)
        self.inp = nn.Linear(3 + 2 + dim, dim)
        self.film = nn.Linear(t_dim, 2 * dim)
        self.gcn = GCNLayer(dim, dim)
        self.gins = nn.ModuleList([GINLayer(dim) for _ in range(layers)])
        self.out = nn.Linear(dim, 3)

    def forward(self, x_t, t, cond2d, adj, adj_norm):
        cond_feat = self.cond_encoder(cond2d, adj, adj_norm)

        h = self.inp(torch.cat([x_t, cond2d, cond_feat], dim=-1))

        scale, shift = self.film(self.time(t)).chunk(2, dim=-1)
        h = h * (1.0 + scale[:, None, :]) + shift[:, None, :]

        h = F.relu(self.gcn(h, adj_norm))
        for layer in self.gins:
            h = F.relu(layer(h, adj))

        return self.out(h)


def build_model(model_type, n_joints=17, dim=128, layers=3, **kwargs):
    """Factory used by train.py, evaluate.py and demo.py."""
    from .lifter import GCNLifter, MLPLifter

    model_type = model_type.lower()
    if model_type == "mlp":
        return MLPLifter(n_joints=n_joints, dim=dim * 4)
    if model_type == "gcn":
        return GCNLifter(n_joints=n_joints, dim=dim, layers=layers)
    if model_type == "ddpm":
        return GraphDenoiser(n_joints=n_joints, dim=dim, layers=layers)
    raise ValueError(f"unknown model type: {model_type}")
