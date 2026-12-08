"""Denoising diffusion probabilistic model over 3D joint coordinates."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Diffusion(nn.Module):
    """Linear-beta DDPM with a standard ancestral sampler."""

    def __init__(self, steps=100, beta_start=1e-4, beta_end=2e-2, prediction_type="x0"):
        super().__init__()
        self.steps = steps
        # "x0" regresses the clean pose directly; "eps" predicts the noise.
        # x0-prediction converges faster on small datasets, which matters more
        # here than the theoretical equivalence of the two parameterisations.
        self.prediction_type = prediction_type

        betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float64)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])

        # Posterior variance of q(x_{t-1} | x_t, x_0).
        post_var = betas * (1.0 - abar_prev) / (1.0 - abar)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("abar", abar.float())
        self.register_buffer("sqrt_abar", abar.sqrt().float())
        self.register_buffer("sqrt_1m_abar", (1.0 - abar).sqrt().float())
        self.register_buffer("post_var", post_var.float())

    def q_sample(self, x0, t, noise):
        """Add noise to a clean pose: x_t = sqrt(abar_t) x_0 + sqrt(1-abar_t) eps."""
        a = self.sqrt_abar[t].view(-1, 1, 1)
        b = self.sqrt_1m_abar[t].view(-1, 1, 1)
        return a * x0 + b * noise

    def training_loss(self, denoiser, x0, cond2d, adj, adj_norm):
        bsz = x0.shape[0]
        t = torch.randint(0, self.steps, (bsz,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred = denoiser(x_t, t, cond2d, adj, adj_norm)
        target = x0 if self.prediction_type == "x0" else noise
        return F.mse_loss(pred, target)

    def to_eps(self, pred, x_t, t):
        """Convert a model output into a noise estimate."""
        if self.prediction_type == "eps":
            return pred
        a = self.sqrt_abar[t].view(-1, 1, 1)
        b = self.sqrt_1m_abar[t].view(-1, 1, 1)
        return (x_t - a * pred) / b.clamp(min=1e-6)

    def to_x0(self, pred, x_t, t):
        """Convert a model output into a clean-pose estimate."""
        if self.prediction_type == "x0":
            return pred
        a = self.sqrt_abar[t].view(-1, 1, 1)
        b = self.sqrt_1m_abar[t].view(-1, 1, 1)
        return (x_t - b * pred) / a.clamp(min=1e-6)

    @torch.no_grad()
    def sample_ddim(self, denoiser, cond2d, adj, adj_norm, n_joints=17, steps=None, eta=0.0):
        """Deterministic DDIM sampling (Song et al., 2021).

        Ancestral DDPM sampling draws from the full conditional distribution, so
        the per-sample variance lands in the error when the metric compares one
        draw against one ground truth. DDIM skips the injected noise, taking a
        near-deterministic path that approximates the conditional mean.
        """
        steps = steps or self.steps
        bsz = cond2d.shape[0]
        x = torch.randn(bsz, n_joints, 3, device=cond2d.device)

        # Evenly spaced subsequence of timesteps, descending.
        seq = torch.linspace(self.steps - 1, 0, steps).round().long()

        for idx, i in enumerate(seq):
            t = torch.full((bsz,), int(i), dtype=torch.long, device=x.device)
            pred = denoiser(x, t, cond2d, adj, adj_norm)

            eps = self.to_eps(pred, x, t)
            x0 = self.to_x0(pred, x, t).clamp(-4.0, 4.0)

            if idx == len(seq) - 1:
                return x0

            abar = self.abar[int(i)]
            abar_next = self.abar[int(seq[idx + 1])]
            sigma = eta * ((1 - abar_next) / (1 - abar)).sqrt() * (1 - abar / abar_next).sqrt()
            direction = (1 - abar_next - sigma ** 2).clamp(min=0).sqrt() * eps
            x = abar_next.sqrt() * x0 + direction
            if sigma > 0:
                x = x + sigma * torch.randn_like(x)

        return x

    @torch.no_grad()
    def sample(self, denoiser, cond2d, adj, adj_norm, n_joints=17, return_trajectory=False):
        """Reverse diffusion from pure noise, conditioned on 2D keypoints."""
        bsz = cond2d.shape[0]
        x = torch.randn(bsz, n_joints, 3, device=cond2d.device)
        trajectory = [x.clone()] if return_trajectory else None

        for i in reversed(range(self.steps)):
            t = torch.full((bsz,), i, dtype=torch.long, device=x.device)
            pred = denoiser(x, t, cond2d, adj, adj_norm)
            eps = self.to_eps(pred, x, t)

            abar = self.abar[i]
            mean = (x - self.betas[i] / (1.0 - abar).sqrt() * eps) / self.alphas[i].sqrt()
            if i > 0:
                mean = mean + self.post_var[i].sqrt() * torch.randn_like(x)
            x = mean

            if return_trajectory:
                trajectory.append(x.clone())

        if return_trajectory:
            return x, trajectory
        return x
