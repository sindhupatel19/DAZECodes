"""Qualitative comparison on real night images (Fig. 'qualitative').

Rows: images from VD-Night-Test (one per capture site, the darkest and busiest ones by default).
Columns: input, Zero-DCE++, Retinexformer, Zero-DCE++dagger(0.4), DAZE, and YOLO11n detections on the DAZE
output vs. on the input (green = detection matched to a ground-truth box at IoU >= 0.5, red = unmatched
ground truth). Everything is computed at the detector input size (long side 640).

  python plots/make_qualitative.py --out ../manuscript/figures/qualitative.pdf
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
from daze.data import read_labels  # noqa: E402
from daze.enh_registry import get_enhancer  # noqa: E402


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def pick_images(n):
    imgs = sorted((ROOT / "splits" / "VD-Night-Test" / "images").iterdir())
    by_site = {}
    for p in imgs:
        site = p.stem.split("_")[0]
        nbox = len(read_labels(p))
        if nbox >= 15 and (site not in by_site or nbox > by_site[site][1]):
            by_site[site] = (p, nbox)
    chosen = sorted(by_site.values(), key=lambda t: -t[1])[:n]
    return [p for p, _ in chosen]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=4)
    args = a.parse_args()
    from ultralytics import YOLO
    det = YOLO(str(ROOT / "weights" / "visdrone" / "yolo11n.pt"))
    R = ROOT / "runs" / "daze"
    cols = [("Input", None), ("Zero-DCE++", "zerodcepp"), ("Retinexformer", "retinexformer"),
            ("Zero-DCE++$^\\dagger$ (0.4)", f"daze:{R / 'c1_zdcepp_dagger_lvl04' / 'enhancer.pt'}"),
            ("DAZE", f"daze:{R / 't4_lam10_lvl04' / 'enhancer.pt'}")]
    enh = {name: get_enhancer(spec) for name, spec in cols if spec}
    files = pick_images(args.n)
    fig, axs = plt.subplots(len(files), len(cols) + 2, figsize=(2.05 * (len(cols) + 2), 1.25 * len(files)))
    axs = np.atleast_2d(axs)
    for r, p in enumerate(files):
        img = Image.open(p).convert("RGB")
        s = 640 / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1)[None].float().div(255).cuda()
        outs = {}
        for c, (name, spec) in enumerate(cols):
            with torch.no_grad():
                y = x if spec is None else enh[name](x)
            arr = (y[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            outs[name] = arr
            axs[r, c].imshow(arr)
            if r == 0:
                axs[r, c].set_title(name, fontsize=7)
        lab = read_labels(p)
        h, w = outs["Input"].shape[:2]
        gt = np.stack([(lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h,
                       (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1) if len(lab) else np.zeros((0, 4))
        for c, name in ((len(cols), "Input"), (len(cols) + 1, "DAZE")):
            res = det.predict(outs[name][..., ::-1].copy(), imgsz=640, conf=0.25, max_det=1000, verbose=False)[0]
            pb = res.boxes.xyxy.cpu().numpy()
            ax = axs[r, c]; ax.imshow(outs[name])
            matched = np.zeros(len(gt), bool)
            if len(pb) and len(gt):
                m = iou(pb, gt)
                for i in np.argsort(-res.boxes.conf.cpu().numpy()):
                    j = int(np.argmax(m[i]))
                    if m[i, j] >= 0.5 and not matched[j]:
                        matched[j] = True
            for (x1, y1, x2, y2), ok in zip(gt, matched):
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=0.5, ec="lime" if ok else "red", fc="none"))
            ax.text(3, h - 6, f"{matched.sum()}/{len(gt)} found", color="white", fontsize=5.5,
                    bbox=dict(fc="black", alpha=0.6, pad=1, lw=0))
            if r == 0:
                ax.set_title(f"Detections ({name})", fontsize=7)
        for ax in axs[r]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300); fig.savefig(str(Path(args.out).with_suffix(".png")), dpi=200)
    print("saved", args.out, [p.name for p in files])


if __name__ == "__main__":
    main()
