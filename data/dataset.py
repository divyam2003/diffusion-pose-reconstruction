import os

import numpy as np
import torch
from torch.utils.data import TensorDataset

from .synthetic import generate


def load_or_generate(path, n_samples, seed, noise_std, occlusion_prob):
    """Load an .npz dataset if present, otherwise synthesise one in memory."""
    if path and os.path.exists(path):
        blob = np.load(path)
        return blob["k2d"], blob["k3d"], blob["vis"]

    data = generate(n_samples, seed=seed, noise_std=noise_std,
                    occlusion_prob=occlusion_prob)
    return data["k2d"], data["k3d"], data["vis"]


def make_datasets(cfg, data_path=None, seed_offset=0):
    """Build torch datasets for train and validation splits."""
    k2d, k3d, vis = load_or_generate(
        data_path,
        cfg["train_samples"] + cfg["val_samples"],
        seed=cfg["seed"] + seed_offset,
        noise_std=cfg["noise_std"],
        occlusion_prob=cfg["occlusion_prob"],
    )

    k2d = torch.from_numpy(k2d)
    k3d = torch.from_numpy(k3d)
    vis = torch.from_numpy(vis)

    n_train = cfg["train_samples"]
    train = TensorDataset(k2d[:n_train], k3d[:n_train], vis[:n_train])
    val = TensorDataset(k2d[n_train:], k3d[n_train:], vis[n_train:])
    return train, val
