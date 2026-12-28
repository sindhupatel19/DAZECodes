"""Method infographics computed directly from the model definitions (no experimental data).

  python plots/make_method_figures.py ../manuscript/figures

Writes
  darksim_components.pdf : (a) three sampled illumination fields G(u) (Eq. 1);
                           (b) noise std vs. signal level for severity levels L1-L5 (Eq. 2);
                           (c) mean output intensity of a mid-grey input per severity level.
  le_curves.pdf          : light-enhancement curves LE_N(I; alpha) (Eq. 3) for N = 1 and N = 8.
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from daze.darksim import DarkSimConfig, SEVERITY_LEVELS, darksim, illumination_field  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
LEVEL_COLORS = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]


def darksim_figure(out):
    cfg = DarkSimConfig()
    fig = plt.figure(figsize=(7.0, 2.6))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.2, 1.2], wspace=0.62)
    left = outer[0, 0].subgridspec(3, 1, hspace=0.35)

    # (a) illumination fields for three seeds / ambient levels
    for k, (seed, g0, ns) in enumerate([(3, 0.02, 1), (7, 0.05, 3), (11, 0.12, 4)]):
        g = torch.Generator(); g.manual_seed(seed)
        G = illumination_field(1, 160, 320, torch.tensor([g0]), cfg, "cpu", g, n_sources=ns)[0, 0].numpy()
        ax = fig.add_subplot(left[k, 0])
        im = ax.imshow(G, cmap="magma", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(f"$g_0$={g0}\nK={ns}", fontsize=6.5, rotation=0, ha="right", va="center")
        for s in ax.spines.values():
            s.set_visible(True)
        if k == 0:
            ax.set_title("(a) Illumination fields $G(\\mathbf{u})$", fontsize=8, loc="left")
    cb = fig.colorbar(im, ax=fig.axes[:3], orientation="vertical", fraction=0.08, pad=0.03)
    cb.ax.tick_params(labelsize=6)

    # (b) noise std vs linear signal level (Eq. 2) for each severity level (expected read noise)
    ax = fig.add_subplot(outer[0, 1])
    mu = np.logspace(-4, 0, 200)
    for (lv, p), c in zip(SEVERITY_LEVELS.items(), LEVEL_COLORS):
        shot = p["shot"]
        read = math.exp(2.18 * math.log(shot) + 1.20)
        ax.loglog(mu, np.sqrt(read + shot * mu), color=c, lw=1.4, label=f"L{lv}")
    ax.loglog(mu, mu, "k--", lw=0.7, label="signal")
    ax.set_xlabel("Linear signal $\\mu$"); ax.set_ylabel("Noise std")
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left")
    ax.set_title("(b) Noise model per level", fontsize=8, loc="left")

    # (c) mean sRGB output for a mid-grey image, per level (with/without light sources)
    ax = fig.add_subplot(outer[0, 2])
    x = torch.full((1, 3, 128, 128), 0.5)
    for ns, hatch, lab in ((0, "", "ambient only"), (2, "//", "K = 2 sources")):
        vals = []
        for lv, p in SEVERITY_LEVELS.items():
            g = torch.Generator(); g.manual_seed(0)
            vals.append(darksim(x, cfg, g=g, g0=p["g0"], shot=p["shot"], n_sources=ns).mean().item())
        off = -0.2 if ns == 0 else 0.2
        ax.bar(np.arange(1, 6) + off, vals, width=0.38, color=LEVEL_COLORS, edgecolor="k", lw=0.4,
               hatch=hatch, label=lab)
    ax.axhline(0.5, color="k", ls="--", lw=0.7)
    ax.text(0.6, 0.515, "input (mid-grey)", ha="left", va="bottom", fontsize=6)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([f"L{i}" for i in range(1, 6)])
    ax.set_ylabel("Mean output intensity"); ax.set_ylim(0, 0.62)
    ax.legend(fontsize=6, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.76))
    ax.set_title("(c) Output brightness per level", fontsize=8, loc="left")

    fig.savefig(out / "darksim_components.pdf", bbox_inches="tight")
    fig.savefig(out / "darksim_components.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def le_figure(out):
    I = np.linspace(0, 1, 400)
    alphas = [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0]
    cmap = plt.get_cmap("coolwarm")
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.3), sharey=True)
    for ax, N in zip(axs, (1, 8)):
        for k, a in enumerate(alphas):
            y = I.copy()
            for _ in range(N):
                y = y + a * y * (1 - y)
            ax.plot(I, y, color=cmap(k / (len(alphas) - 1)), lw=1.3, label=f"$\\alpha$={a:g}")
        ax.set_title(f"N = {N} iteration{'s' if N > 1 else ''}", fontsize=8)
        ax.set_xlabel("Input intensity $I$")
        ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axs[0].set_ylabel("$\\mathrm{LE}_N(I;\\alpha)$")
    axs[1].legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.savefig(out / "le_curves.pdf", bbox_inches="tight")
    fig.savefig(out / "le_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures"); out.mkdir(parents=True, exist_ok=True)
    darksim_figure(out); le_figure(out)
    print("saved", *sorted(p.name for p in out.glob("*")))
