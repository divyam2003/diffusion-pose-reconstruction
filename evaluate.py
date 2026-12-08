"""Evaluate checkpoints and print a comparison table.

    python evaluate.py --ckpt runs/ddpm.pt --ckpt runs/gcn.pt --ckpt runs/mlp.pt
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader, Subset

from data import PARENTS, make_datasets
from metrics import all_metrics
from models import Diffusion, build_model
from models.gcn import build_adjacency


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = build_model(ckpt["model_type"], n_joints=cfg["n_joints"],
                        dim=cfg["dim"], layers=cfg["graph_layers"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    diff = Diffusion(steps=cfg.get("diffusion_steps", 1000),
                     prediction_type=cfg.get("prediction_type", "x0")) \
        if ckpt["model_type"] == "ddpm" else None
    return model, ckpt["model_type"], diff, cfg


@torch.no_grad()
def predict(model, model_type, diff, k2d, adj, adj_norm, n_joints, sampler="ddim",
            ddim_steps=None):
    if model_type == "ddpm":
        if sampler == "ddim":
            return diff.sample_ddim(model, k2d, adj, adj_norm, n_joints=n_joints,
                                    steps=ddim_steps)
        return diff.sample(model, k2d, adj, adj_norm, n_joints=n_joints)
    return model(k2d, adj, adj_norm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", action="append", required=True,
                        help="checkpoint path; repeat for several models")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data", default=None)
    parser.add_argument("--n", type=int, default=250, help="validation samples to score")
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    parser.add_argument("--ddim-steps", type=int, default=None,
                        help="reverse steps for DDIM (default: all diffusion steps)")
    parser.add_argument("--samples", type=int, default=1,
                        help="average this many samples per input (diffusion only)")
    args = parser.parse_args()

    any_model, _, _, cfg = load_checkpoint(args.ckpt[0])
    n_joints = cfg["n_joints"]
    adj, adj_norm = build_adjacency(PARENTS)

    _, val_ds = make_datasets(cfg, data_path=args.data)
    subset = Subset(val_ds, range(min(args.n, len(val_ds))))
    loader = DataLoader(subset, batch_size=args.batch_size)

    labels = {"mlp": "Baseline MLP lift",
              "gcn": "+ GCN encoder",
              "ddpm": "Full: GCN + DDPM"}

    print()
    print("| Model | MPJPE (mm) | p-MPJPE (mm) | PCK@150mm |")
    print("|---|---|---|---|")

    for path in args.ckpt:
        model, model_type, diff, cfg = load_checkpoint(path)
        totals = {"mpjpe_mm": 0.0, "p_mpjpe_mm": 0.0, "pck_150mm": 0.0}
        count = 0
        for k2d, k3d, _ in loader:
            pred = predict(model, model_type, diff, k2d, adj, adj_norm, n_joints,
                           sampler=args.sampler, ddim_steps=args.ddim_steps)
            for _ in range(args.samples - 1):
                pred = pred + predict(model, model_type, diff, k2d, adj, adj_norm,
                                      n_joints, sampler=args.sampler,
                                      ddim_steps=args.ddim_steps)
            if args.samples > 1:
                pred = pred / args.samples
            m = all_metrics(pred, k3d, torso_mm=cfg["torso_mm"])
            for key in totals:
                totals[key] += m[key] * k2d.shape[0]
            count += k2d.shape[0]

        avg = {k: v / count for k, v in totals.items()}
        suffix = f", {args.samples}x mean" if args.samples > 1 else ""
        print(f"| {labels.get(model_type, model_type)}{suffix} | {avg['mpjpe_mm']:.1f} | "
              f"{avg['p_mpjpe_mm']:.1f} | {avg['pck_150mm'] * 100:.1f}% |")
        print(f"  ({os.path.basename(path)}, {count} samples)")

    print()


if __name__ == "__main__":
    main()
