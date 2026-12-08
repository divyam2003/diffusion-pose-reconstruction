"""Pose evaluation metrics: MPJPE, p-MPJPE (Procrustes) and PCK."""

import torch


def mpjpe(pred, gt):
    """Mean per-joint position error in normalised units.

    Args:
        pred, gt: (B, V, 3) root-relative poses.
    """
    return torch.linalg.norm(pred - gt, dim=-1).mean()


def procrustes_align(pred, gt, scale=True):
    """Rigid (+ optional scale) alignment of a single pose onto the target."""
    mu_p, mu_g = pred.mean(0), gt.mean(0)
    p, g = pred - mu_p, gt - mu_g

    if scale:
        s = g.norm() / p.norm().clamp(min=1e-8)
        p = p * s

    h = p.t() @ g
    u, _, vt = torch.linalg.svd(h)
    r = vt.t() @ u.t()
    if torch.det(r) < 0:
        # Reject the reflection: flip the smallest singular direction.
        vt = vt.clone()
        vt[-1] *= -1
        r = vt.t() @ u.t()

    # Translate back onto the target's centroid; without this the residual
    # contains the centroid offset and the error is inflated.
    return (p @ r.t()) + mu_g


def p_mpjpe(pred, gt, scale=True):
    """MPJPE after per-sample Procrustes alignment."""
    errors = [
        torch.linalg.norm(procrustes_align(pred[i], gt[i], scale=scale) - gt[i], dim=-1).mean()
        for i in range(pred.shape[0])
    ]
    return torch.stack(errors).mean()


def pck(pred, gt, threshold, scale_factor):
    """Percentage of correct keypoints within `threshold` mm."""
    dist = torch.linalg.norm(pred - gt, dim=-1) * scale_factor
    return (dist < threshold).float().mean()


def all_metrics(pred, gt, torso_mm=400.0):
    """Convenience wrapper returning metrics in millimetres."""
    return {
        "mpjpe_mm": (mpjpe(pred, gt) * torso_mm).item(),
        "p_mpjpe_mm": (p_mpjpe(pred, gt) * torso_mm).item(),
        "pck_150mm": pck(pred, gt, 150.0, torso_mm).item(),
    }
