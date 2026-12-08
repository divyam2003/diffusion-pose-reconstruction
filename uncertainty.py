"""Does the diffusion model's spread actually indicate its error?

A distributional pose model is only worth the extra compute if its samples
carry information. This script draws k poses per input with the ancestral
sampler and checks whether the per-sample spread correlates with the actual
error of that sample.

    python uncertainty.py --ckpt runs/ddpm.pt --n 100 --k 8
"""

import argparse

import torch

from data import PARENTS, make_datasets
from metrics import mpjpe
from models import Diffusion, build_model
from models.gcn import build_adjacency


def spearman(x, y):
    """Spearman rank correlation, without a scipy dependency."""
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return (rx @ ry) / (rx.norm() * ry.norm()).clamp(min=1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/ddpm.pt")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--k", type=int, default=8, help="samples per input")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = build_model("ddpm", n_joints=cfg["n_joints"], dim=cfg["dim"],
                        layers=cfg["graph_layers"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    diff = Diffusion(steps=cfg["diffusion_steps"],
                     prediction_type=cfg["prediction_type"])
    adj, adj_norm = build_adjacency(PARENTS)

    _, val_ds = make_datasets(cfg)
    k2d = torch.stack([val_ds[i][0] for i in range(min(args.n, len(val_ds)))])
    k3d = torch.stack([val_ds[i][1] for i in range(min(args.n, len(val_ds)))])

    with torch.no_grad():
        samples = torch.stack([
            diff.sample(model, k2d, adj, adj_norm, n_joints=cfg["n_joints"])
            for _ in range(args.k)
        ])  # (k, N, V, 3)

    spread = samples.std(dim=0).mean(dim=(1, 2))          # (N,) per-input ambiguity
    error = (samples - k3d.unsqueeze(0)).norm(dim=-1).mean(dim=(0, 2))  # (N,) mean error
    scale = 400.0

    print(f"inputs: {k2d.shape[0]}   samples per input: {args.k}")
    print(f"mean spread      : {spread.mean().item() * scale:6.1f} mm")
    print(f"mean error       : {error.mean().item() * scale:6.1f} mm")
    print(f"spearman(spread, error): {spearman(spread, error).item():+.3f}")
    print("\nPositive rank correlation means inputs the model is less sure about")
    print("are also the inputs it actually gets wrong more often.")


if __name__ == "__main__":
    main()
