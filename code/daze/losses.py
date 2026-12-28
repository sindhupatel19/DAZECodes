"""Zero-reference losses (Zero-DCE) and Object-aware Feature Consistency (Eq. 4)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialConsistency(nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.zeros(4, 1, 3, 3)
        k[0, 0, 1, 0], k[1, 0, 1, 2], k[2, 0, 0, 1], k[3, 0, 2, 1] = -1, -1, -1, -1
        k[:, 0, 1, 1] = 1
        self.register_buffer("k", k)

    def forward(self, inp, out):
        a = F.avg_pool2d(inp.mean(1, keepdim=True), 4)
        b = F.avg_pool2d(out.mean(1, keepdim=True), 4)
        da = F.conv2d(a, self.k, padding=1)
        db = F.conv2d(b, self.k, padding=1)
        return ((da - db) ** 2).sum(1).mean()


def exposure_loss(out, level=0.6, patch=16):
    m = F.avg_pool2d(out.mean(1, keepdim=True), patch)
    return ((m - level) ** 2).mean()


def color_loss(out):
    r, g, b = out.mean((2, 3)).unbind(1)
    drg, drb, dgb = (r - g) ** 2, (r - b) ** 2, (g - b) ** 2
    return torch.sqrt(drg ** 2 + drb ** 2 + dgb ** 2 + 1e-12).mean()


def tv_loss(A):
    b, c, h, w = A.shape
    dh = ((A[:, :, 1:] - A[:, :, :-1]) ** 2).sum() / ((h - 1) * w)
    dw = ((A[..., 1:] - A[..., :-1]) ** 2).sum() / (h * (w - 1))
    return 2 * (dh + dw) / b


class ZeroReferenceLoss(nn.Module):
    """L_zr with the official Zero-DCE++ weights (spa, exp, col, tv) = (1, 10, 5, 1600)."""

    def __init__(self, w_spa=1.0, w_exp=10.0, w_col=5.0, w_tv=1600.0, exp_level=0.6):
        super().__init__()
        self.spa = SpatialConsistency()
        self.w = dict(spa=w_spa, exp=w_exp, col=w_col, tv=w_tv)
        self.exp_level = exp_level

    def forward(self, inp, out, A):
        terms = {
            "spa": self.spa(inp, out),
            "exp": exposure_loss(out, self.exp_level),
            "col": color_loss(out),
            "tv": tv_loss(A),
        }
        total = sum(self.w[k] * v for k, v in terms.items() if self.w[k] > 0)
        return total, terms


def _standardize(f, eps=1e-5):
    # per-position channel standardisation nu(F)_p
    return (f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + eps)


def ofc_loss(feats_e, feats_c, box_mask=None, beta=4.0):
    """Object-aware feature consistency, Eq. (4).

    feats_e / feats_c: lists of (B,C,H,W) tensors (enhanced / clean, clean detached).
    box_mask: (B,1,H,W) binary mask at input resolution, or None.
    beta = 0 gives the global FC variant.
    """
    total = 0.0
    for fe, fc in zip(feats_e, feats_c):
        d = (_standardize(fe.float()) - _standardize(fc.float())).abs().mean(1, keepdim=True)
        if box_mask is not None and beta > 0:
            Bl = F.adaptive_max_pool2d(box_mask, fe.shape[-2:])
            M = 1.0 + beta * Bl
        else:
            M = torch.ones_like(d)
        total = total + (M * d).sum((1, 2, 3)).div(M.sum((1, 2, 3))).mean()
    return total / len(feats_e)
