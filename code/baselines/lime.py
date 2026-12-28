"""LIME (Guo, Li, Ling, TIP 2017) re-implementation, refinement strategy III without denoising.

  T_hat(x) = max_c L_c(x)
  T = argmin_T ||T - T_hat||^2 + alpha * sum_d W_d (grad_d T)^2,  W_d = 1 / (|grad_d T_hat| + eps)
  R = L / max(T^gamma, eps)

  python baselines/lime.py <in_dir> <out_dir> [--alpha 0.15 --gamma 0.8]
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from PIL import Image


def refine(t_hat, alpha=0.15, eps=1e-3):
    h, w = t_hat.shape
    n = h * w
    # forward differences (Neumann boundary)
    dx = np.zeros_like(t_hat); dx[:, :-1] = t_hat[:, 1:] - t_hat[:, :-1]
    dy = np.zeros_like(t_hat); dy[:-1, :] = t_hat[1:, :] - t_hat[:-1, :]
    wx = (1.0 / (np.abs(dx) + eps)).ravel()
    wy = (1.0 / (np.abs(dy) + eps)).ravel()
    idx = np.arange(n).reshape(h, w)
    # Dx, Dy as sparse forward-difference operators
    rx = idx[:, :-1].ravel(); cx = idx[:, 1:].ravel()
    Dx = sp.coo_matrix((np.r_[-np.ones(rx.size), np.ones(rx.size)], (np.r_[rx, rx], np.r_[rx, cx])), shape=(n, n)).tocsr()
    ry = idx[:-1, :].ravel(); cy = idx[1:, :].ravel()
    Dy = sp.coo_matrix((np.r_[-np.ones(ry.size), np.ones(ry.size)], (np.r_[ry, ry], np.r_[ry, cy])), shape=(n, n)).tocsr()
    A = sp.identity(n, format="csr") + alpha * (Dx.T @ sp.diags(wx) @ Dx + Dy.T @ sp.diags(wy) @ Dy)
    t = spla.spsolve(A.tocsc(), t_hat.ravel())
    return np.clip(t.reshape(h, w), eps, 1.0)


def lime(img, alpha=0.15, gamma=0.8, max_side=720):
    """img: float RGB in [0,1]. Illumination is refined at <= max_side for tractability, then upsampled."""
    h, w = img.shape[:2]
    t_hat = img.max(axis=2)
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        small = np.asarray(Image.fromarray((t_hat * 255).astype(np.uint8)).resize((int(w * s), int(h * s)), Image.BILINEAR),
                           np.float32) / 255.0
        t = refine(small, alpha)
        t = np.asarray(Image.fromarray(t.astype(np.float32), mode="F").resize((w, h), Image.BILINEAR))
    else:
        t = refine(t_hat, alpha)
    t = np.clip(t, 1e-3, 1.0) ** gamma
    return np.clip(img / t[..., None], 0, 1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("inp"); a.add_argument("out")
    a.add_argument("--alpha", type=float, default=0.15)
    a.add_argument("--gamma", type=float, default=0.8)
    args = a.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(args.inp).glob("*")):
        if p.suffix.lower() not in (".jpg", ".png", ".jpeg"):
            continue
        img = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0
        Image.fromarray((lime(img, args.alpha, args.gamma) * 255).round().astype(np.uint8)).save(out / (p.stem + ".png"))


if __name__ == "__main__":
    main()
