"""DarkSim-UAV: physics-motivated nighttime aerial degradation (paper Sec. 3.1).

All ops are batched torch ops on [0,1] RGB tensors (B,3,H,W) so they run on GPU
inside the training loop. Each component can be switched off for the
DarkSim ablation (paper Table "abl-darksim").
"""
import math
from dataclasses import dataclass

import torch


@dataclass
class DarkSimConfig:
    gamma: float = 2.2
    g0_range: tuple = (0.01, 0.20)          # ambient exposure, sampled log-uniformly
    max_sources: int = 4                    # K ~ U{0..max_sources}
    sigma_range: tuple = (0.05, 0.25)       # light-source spread (normalised coords)
    amp_range: tuple = (0.1, 0.6)
    wr_range: tuple = (1.0, 1.3)            # colour cast gains
    wb_range: tuple = (0.6, 1.0)
    shot_range: tuple = (1e-4, 1.2e-2)      # Brooks et al. 2019
    # ablation switches
    linearize: bool = True
    illumination_field: bool = True
    color_cast: bool = True
    noise: bool = True
    quantize: bool = True


def _log_uniform(lo, hi, n, device, g=None):
    u = torch.rand(n, device=device, generator=g)
    return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


def _uniform(lo, hi, shape, device, g=None):
    return lo + (hi - lo) * torch.rand(shape, device=device, generator=g)


def illumination_field(b, h, w, g0, cfg, device, g=None, n_sources=None):
    """Eq. (1): G(u) = min(1, g0 + sum_k a_k exp(-||u-c_k||^2 / 2 s_k^2))."""
    ys = torch.linspace(0, 1, h, device=device).view(1, 1, h, 1)
    xs = torch.linspace(0, 1, w, device=device).view(1, 1, 1, w)
    G = g0.view(b, 1, 1, 1).expand(b, 1, h, w).clone()
    if not cfg.illumination_field:
        return G
    K = cfg.max_sources
    if n_sources is None:
        active = torch.randint(0, K + 1, (b,), device=device, generator=g)
    else:
        active = torch.full((b,), n_sources, device=device)
    for k in range(K):
        on = (active > k).float().view(b, 1, 1, 1)
        cy = torch.rand(b, device=device, generator=g).view(b, 1, 1, 1)
        cx = torch.rand(b, device=device, generator=g).view(b, 1, 1, 1)
        s = _uniform(*cfg.sigma_range, (b,), device, g).view(b, 1, 1, 1)
        a = _uniform(*cfg.amp_range, (b,), device, g).view(b, 1, 1, 1)
        G = G + on * a * torch.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * s ** 2))
    return G.clamp(max=1.0)


def darksim(x, cfg=DarkSimConfig(), g=None, g0=None, shot=None, n_sources=None):
    """Degrade clean images x in [0,1] (B,3,H,W) into synthetic night images.

    g0 / shot / n_sources may be fixed (tensors or floats) to build the graded
    VD-Dark-Syn test levels; otherwise they are sampled per image.
    """
    b, _, h, w = x.shape
    dev = x.device
    xl = x.clamp(0, 1) ** cfg.gamma if cfg.linearize else x.clamp(0, 1)

    if g0 is None:
        g0 = _log_uniform(*cfg.g0_range, b, dev, g)
    g0 = torch.as_tensor(g0, device=dev, dtype=x.dtype).expand(b)
    G = illumination_field(b, h, w, g0, cfg, dev, g, n_sources)

    if cfg.color_cast:
        wr = _uniform(*cfg.wr_range, (b,), dev, g)
        wb = _uniform(*cfg.wb_range, (b,), dev, g)
        wgt = torch.stack([wr, torch.ones_like(wr), wb], 1).view(b, 3, 1, 1)
    else:
        wgt = torch.ones(b, 3, 1, 1, device=dev)

    mu = (G * wgt * xl).clamp(0, 1)

    if cfg.noise:
        if shot is None:
            shot = _log_uniform(*cfg.shot_range, b, dev, g)
        shot = torch.as_tensor(shot, device=dev, dtype=x.dtype).expand(b)
        log_read = 2.18 * torch.log(shot) + 1.20 + 0.26 * torch.randn(b, device=dev, generator=g)
        read = torch.exp(log_read)
        var = read.view(b, 1, 1, 1) + shot.view(b, 1, 1, 1) * mu
        y = mu + torch.sqrt(var) * torch.randn(mu.shape, device=dev, generator=g)
    else:
        y = mu

    y = y.clamp(0, 1)
    if cfg.linearize:
        y = y.clamp_min(1e-8) ** (1.0 / cfg.gamma)
    if cfg.quantize:
        y = torch.round(y * 255.0) / 255.0
    return y


# Fixed severity levels for VD-Dark-Syn (paper Sec. 4.1)
SEVERITY_LEVELS = {
    1: dict(g0=0.20, shot=1e-4),
    2: dict(g0=0.10, shot=10 ** -3.5),
    3: dict(g0=0.05, shot=1e-3),
    4: dict(g0=0.025, shot=10 ** -2.5),
    5: dict(g0=0.01, shot=1e-2),
}
SEVERITY_SOURCES = 2  # same seed for every level -> identical light placement
