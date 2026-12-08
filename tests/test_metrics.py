"""Sanity checks for the metrics.

    python tests/test_metrics.py
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics import mpjpe, p_mpjpe, procrustes_align  # noqa: E402


def rotation_y(theta):
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_alignment_recovers_rotation():
    torch.manual_seed(0)
    gt = torch.randn(17, 3) * 0.5
    for theta in (0.0, 0.9, 2.5, -1.7):
        pred = gt @ rotation_y(theta).t()
        err = (procrustes_align(pred, gt) - gt).norm(dim=-1).mean()
        assert err < 1e-4, f"theta={theta}: residual {err:.6f}"


def test_error_is_translation_invariant():
    """Shifting both poses equally must not change the aligned error."""
    torch.manual_seed(1)
    gt = (torch.randn(1, 17, 3) * 0.5)
    pred = gt @ rotation_y(1.1).t() + torch.randn(1, 17, 3) * 0.01
    a = p_mpjpe(pred, gt).item()
    b = p_mpjpe(pred + 3.0, gt + 3.0).item()
    assert abs(a - b) < 1e-5, f"{a:.6f} vs {b:.6f}"


def test_p_mpjpe_never_exceeds_mpjpe():
    torch.manual_seed(2)
    gt = torch.randn(4, 17, 3) * 0.5
    pred = gt @ rotation_y(0.7).t() + torch.randn(4, 17, 3) * 0.05
    assert p_mpjpe(pred, gt).item() <= mpjpe(pred, gt).item() + 1e-6


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all metric checks passed")
