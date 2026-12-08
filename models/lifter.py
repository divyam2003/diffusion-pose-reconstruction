"""Deterministic baselines: a plain MLP lifter and a GCN regression lifter."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gcn import GCNLayer, GraphEncoder


class MLPLifter(nn.Module):
    """Flattens all keypoints and regresses 3D pose directly.

    Treats joints as independent coordinates, which is exactly the assumption
    the graph model is meant to improve on.
    """

    def __init__(self, n_joints=17, dim=512, depth=2):
        super().__init__()
        layers = []
        cin = n_joints * 2
        for _ in range(depth):
            layers += [nn.Linear(cin, dim), nn.ReLU()]
            cin = dim
        layers += [nn.Linear(cin, n_joints * 3)]
        self.net = nn.Sequential(*layers)
        self.n_joints = n_joints

    def forward(self, k2d, adj=None, adj_norm=None):
        b = k2d.shape[0]
        return self.net(k2d.flatten(1)).view(b, self.n_joints, 3)


class GCNLifter(nn.Module):
    """Graph encoder with a per-joint regression head."""

    def __init__(self, n_joints=17, dim=128, layers=3):
        super().__init__()
        self.encoder = GraphEncoder(2, dim, layers)
        self.head = nn.Linear(dim, 3)

    def forward(self, k2d, adj, adj_norm):
        h = self.encoder(k2d, adj, adj_norm)
        return self.head(h)
