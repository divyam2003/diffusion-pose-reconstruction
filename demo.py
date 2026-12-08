"""Reconstruct 3D pose for one sample and save a comparison figure.

    python demo.py --ckpt runs/ddpm.pt --sample 3 --steps 100
"""

import argparse

import numpy as np
import torch

from data import JOINT_NAMES, PARENTS, generate
from metrics import all_metrics
from models import Diffusion, build_model
from models.gcn import build_adjacency


def plot(pred, gt, k2d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 4.2))

    ax = fig.add_subplot(1, 3, 1)
    ax.scatter(k2d[:, 0], -k2d[:, 1], s=28, c="#1f77b4")
    for j, p in enumerate(PARENTS):
        if p >= 0:
            ax.plot([k2d[j, 0], k2d[p, 0]], [-k2d[j, 1], -k2d[p, 1]], c="#1f77b4", lw=2)
    ax.set_title("Input: 2D keypoints")
    ax.set_aspect("equal")
    ax.axis("off")

    for ax, pose, title, colour in [
        (fig.add_subplot(1, 3, 2, projection="3d"), gt, "Ground truth 3D", "#2ca02c"),
        (fig.add_subplot(1, 3, 3, projection="3d"), pred, "Predicted 3D", "#d62728"),
    ]:
        ax.scatter(*pose.T, s=24, c=colour)
        for j, p in enumerate(PARENTS):
            if p >= 0:
                ax.plot(*zip(pose[j], pose[p]), c=colour, lw=2)
        ax.set_title(title)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=12, azim=-70)
        ax.set_xlabel("x")
        ax.set_ylabel("z")
        ax.set_zlabel("y")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/ddpm.pt")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50,
                        help="reverse steps used for sampling")
    parser.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    parser.add_argument("--out", default="demo_pose.png")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = build_model(ckpt["model_type"], n_joints=cfg["n_joints"],
                        dim=cfg["dim"], layers=cfg["graph_layers"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    diff = Diffusion(steps=cfg.get("diffusion_steps", 1000),
                     prediction_type=cfg.get("prediction_type", "x0")) \
        if ckpt["model_type"] == "ddpm" else None

    data = generate(64, seed=1234, noise_std=cfg["noise_std"],
                    occlusion_prob=cfg["occlusion_prob"])
    k2d = torch.from_numpy(data["k2d"][args.sample:args.sample + 1])
    k3d = torch.from_numpy(data["k3d"][args.sample:args.sample + 1])

    adj, adj_norm = build_adjacency(PARENTS)
    with torch.no_grad():
        if diff is not None:
            if args.sampler == "ddim":
                pred = diff.sample_ddim(model, k2d, adj, adj_norm,
                                        n_joints=cfg["n_joints"], steps=args.steps)
            else:
                pred = diff.sample(model, k2d, adj, adj_norm, n_joints=cfg["n_joints"])
        else:
            pred = model(k2d, adj, adj_norm)

    m = all_metrics(pred, k3d, torso_mm=cfg["torso_mm"])
    print(f"sample {args.sample}: MPJPE {m['mpjpe_mm']:.1f} mm, "
          f"p-MPJPE {m['p_mpjpe_mm']:.1f} mm, PCK@150mm {m['pck_150mm'] * 100:.0f}%")

    per_joint = torch.linalg.norm(pred[0] - k3d[0], dim=-1) * cfg["torso_mm"]
    order = torch.argsort(per_joint, descending=True)
    print("worst joints:", ", ".join(f"{JOINT_NAMES[i]} {per_joint[i]:.0f}mm" for i in order[:4]))

    plot(pred[0].numpy(), k3d[0].numpy(), k2d[0].numpy(), args.out)


if __name__ == "__main__":
    main()
