"""Dataset sample figure (paper Fig. 'dataset'). Needs only the raw data, no trained models.

Row 1: three VisDrone daytime training images and three real night images (VD-Night-Real), with
       ground-truth boxes.
Row 2: the first daytime image degraded by DarkSim-UAV at severity levels L1..L5 (VD-Dark-Syn) and by the
       unseen VD-Dark-Alt pipeline.

  python plots/make_dataset_figure.py --day <3 train images> --night <3 night images> --out ../manuscript/figures/dataset_samples.pdf
  (without --day/--night, representative images are picked automatically)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from daze.darksim import DarkSimConfig, SEVERITY_LEVELS, SEVERITY_SOURCES, darksim  # noqa: E402
from daze.data import read_labels  # noqa: E402
from make_splits import alt_tf  # noqa: E402


def show(ax, img, boxes=None, title=""):
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=7)
    if boxes is not None:
        h, w = img.shape[:2]
        for _, cx, cy, bw, bh in boxes:
            ax.add_patch(patches.Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h,
                                           lw=0.35, ec="lime", fc="none"))


def load(p, long=960):
    im = Image.open(p).convert("RGB")
    s = long / max(im.size)
    return np.asarray(im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR))


def auto_pick(folder, n, step):
    files = sorted(Path(folder).iterdir())
    return [files[i] for i in np.linspace(0, len(files) - 1, n * step).astype(int)[::step]][:n]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--day", nargs="*")
    a.add_argument("--night", nargs="*")
    a.add_argument("--out", required=True)
    args = a.parse_args()
    day = [Path(p) for p in args.day] if args.day else auto_pick(
        ROOT / "datasets" / "VisDrone" / "VisDrone2019-DET-train" / "images", 3, 7)
    night = [Path(p) for p in args.night] if args.night else auto_pick(ROOT / "splits" / "VD-Night-Test" / "images", 3, 5)

    fig, axs = plt.subplots(2, 6, figsize=(7.2, 2.6))
    for j, p in enumerate(day):
        show(axs[0, j], load(p), read_labels(p), f"VisDrone-train (day) #{j + 1}")
    for j, p in enumerate(night):
        show(axs[0, 3 + j], load(p), read_labels(p), f"VD-Night-Real #{j + 1}")

    src = load(day[0])
    x = torch.from_numpy(src).permute(2, 0, 1)[None].float() / 255
    for k, lv in enumerate(SEVERITY_LEVELS):
        g = torch.Generator(); g.manual_seed(0)
        y = darksim(x, DarkSimConfig(), g=g, **SEVERITY_LEVELS[lv], n_sources=SEVERITY_SOURCES)
        show(axs[1, k], (y[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8), title=f"VD-Dark-Syn L{lv}")
    show(axs[1, 5], np.asarray(alt_tf(0)(src, None)), title="VD-Dark-Alt")
    fig.tight_layout(pad=0.25)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300); fig.savefig(str(Path(args.out).with_suffix(".png")), dpi=200)
    print("saved", args.out, [p.name for p in day + night])


if __name__ == "__main__":
    main()
