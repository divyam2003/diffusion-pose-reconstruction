"""Train a 2D->3D pose lifter.

    python train.py --config configs/default.json --model ddpm
    python train.py --config configs/default.json --model gcn --out runs/gcn.pt
    python train.py --config configs/default.json --model mlp --out runs/mlp.pt
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import PARENTS, make_datasets
from metrics import mpjpe
from models import Diffusion, build_model
from models.gcn import build_adjacency


def load_config(path, **overrides):
    cfg = {}
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


@torch.no_grad()
def evaluate(model, model_type, diff, loader, adj, adj_norm, n_joints, ddim_steps=25):
    """Validation error. Diffusion models are scored with a short DDIM sampler:
    full ancestral sampling is too slow to run every few hundred steps, and its
    injected noise makes the validation curve jittery."""
    model.eval()
    total, count = 0.0, 0
    for k2d, k3d, _ in loader:
        if model_type == "ddpm":
            pred = diff.sample_ddim(model, k2d, adj, adj_norm,
                                    n_joints=n_joints, steps=ddim_steps)
        else:
            pred = model(k2d, adj, adj_norm)
        total += mpjpe(pred, k3d).item() * k2d.shape[0]
        count += k2d.shape[0]
    model.train()
    return total / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--model", default="ddpm", choices=["mlp", "gcn", "ddpm"])
    parser.add_argument("--data", default=None, help="optional .npz dataset")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, steps=args.steps, seed=args.seed)
    torch.manual_seed(cfg["seed"])

    out_path = args.out or f"runs/{args.model}.pt"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    n_joints = cfg["n_joints"]
    adj, adj_norm = build_adjacency(PARENTS)

    train_ds, val_ds = make_datasets(cfg, data_path=args.data)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    # Validation uses a fixed slice so the checkpoint comparison is stable.
    val_loader = DataLoader(torch.utils.data.Subset(val_ds, range(min(256, len(val_ds)))),
                            batch_size=256)

    model = build_model(args.model, n_joints=n_joints, dim=cfg["dim"],
                        layers=cfg["graph_layers"])
    diff = Diffusion(steps=cfg["diffusion_steps"],
                     prediction_type=cfg["prediction_type"]) if args.model == "ddpm" else None
    print(f"model={args.model}  params={sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["steps"])

    best = float("inf")
    step = 0
    started = time.time()
    model.train()

    while step < cfg["steps"]:
        for k2d, k3d, _ in train_loader:
            step += 1
            if args.model == "ddpm":
                loss = diff.training_loss(model, k3d, k2d, adj, adj_norm)
            else:
                loss = F.mse_loss(model(k2d, adj, adj_norm), k3d)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()

            if step % 100 == 0:
                elapsed = time.time() - started
                print(f"step {step:5d}  loss {loss.item():.6f}  {elapsed:6.1f}s")

            if step % 300 == 0 or step == cfg["steps"]:
                val = evaluate(model, args.model, diff, val_loader, adj, adj_norm, n_joints,
                               ddim_steps=cfg.get("eval_ddim_steps", 25))
                print(f"  val MPJPE {val:.5f} (normalised, torso = 1)")
                if val < best:
                    best = val
                    torch.save({
                        "model_type": args.model,
                        "config": cfg,
                        "state_dict": model.state_dict(),
                        "val_mpjpe": val,
                        "step": step,
                    }, out_path)
                    print(f"  saved {out_path}")

            if step >= cfg["steps"]:
                break

    print(f"done in {time.time() - started:.1f}s  best val MPJPE {best:.5f}")


if __name__ == "__main__":
    main()
