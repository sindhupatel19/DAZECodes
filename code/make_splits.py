"""Build every evaluation split used in the paper (Sec. 4.1, Table "datasets").

  python make_splits.py night  --src <VisDrone val images> <VisDrone test-dev images> --out splits/VD-Night-Real
  python make_splits.py syn    --src <VisDrone val images> --out splits/VD-Dark-Syn     # L1..L5
  python make_splits.py alt    --src <VisDrone val images> --out splits/VD-Dark-Alt
  python make_splits.py day    --src <VisDrone val images> --out splits/VD-Day          # Table abl-daytime
  python make_splits.py augtrain --src <VisDrone train images> --out splits/VD-train-darksim  # baseline (b) / DAZE+FT

The 'night' split writes a contact sheet (contact_*.jpg) so you can MANUALLY
reject false positives (dark daytime scenes) by deleting them from
night_list.txt, then re-run with --from-list night_list.txt.
"""
import argparse
import csv
import io
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from daze.darksim import DarkSimConfig, SEVERITY_LEVELS, SEVERITY_SOURCES, darksim
from daze.data import list_images, mean_luma, read_labels
from daze.splits import copy_label, write_yaml


def all_images(srcs):
    return [p for s in srcs for p in list_images(s)]


def contact_sheets(paths, out, per_sheet=48, thumb=200):
    for k in range(0, len(paths), per_sheet):
        chunk = paths[k:k + per_sheet]
        cols = 8
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 14)), "white")
        from PIL import ImageDraw
        d = ImageDraw.Draw(sheet)
        for j, p in enumerate(chunk):
            im = Image.open(p).convert("RGB"); im.thumbnail((thumb, thumb))
            x, y = (j % cols) * thumb, (j // cols) * (thumb + 14)
            sheet.paste(im, (x, y)); d.text((x + 2, y + thumb), p.stem[:30], fill="black")
        sheet.save(out / f"contact_{k // per_sheet:03d}.jpg", quality=85)


def to_split(paths, out, transform=None, ext=".png"):
    img_dir = out / "images"; img_dir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        dst = img_dir / (p.stem + ext)
        if transform is None:
            shutil.copy(p, img_dir / p.name); dst = img_dir / p.name
        else:
            arr = np.asarray(Image.open(p).convert("RGB"))
            transform(arr, p).save(dst)
        copy_label(p, dst)
    n_boxes = sum(len(read_labels(p)) for p in paths)
    print(f"[{out.name}] images={len(paths)} boxes={n_boxes}")
    return write_yaml(out)


def darksim_tf(level=None, seed=0, device="cuda" if torch.cuda.is_available() else "cpu"):
    g = torch.Generator(device=device); g.manual_seed(seed)

    def f(arr, _):
        x = torch.from_numpy(arr).permute(2, 0, 1)[None].float().div(255).to(device)
        kw = {} if level is None else dict(**SEVERITY_LEVELS[level], n_sources=SEVERITY_SOURCES)
        y = darksim(x, DarkSimConfig(), g=g, **kw)
        return Image.fromarray((y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
    return f


def alt_tf(seed=0):
    """Independent degradation unseen in training: gamma darkening + Gaussian noise + JPEG."""
    rng = np.random.default_rng(seed)

    def f(arr, _):
        x = arr.astype(np.float32) / 255.0
        y = rng.uniform(0.1, 0.5) * x ** rng.uniform(2.0, 3.5)
        y = np.clip(y + rng.normal(0, rng.uniform(0.01, 0.04), y.shape), 0, 1)
        buf = io.BytesIO()
        Image.fromarray((y * 255).round().astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(60, 91)))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return f


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["night", "day", "syn", "alt", "augtrain"])
    a.add_argument("--src", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--tau", type=float, default=0.20, help="night threshold on mean luma")
    a.add_argument("--from-list", help="use a manually curated image list instead of thresholding")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--aug-prob", type=float, default=0.5)
    args = a.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    paths = all_images(args.src)

    if args.mode in ("night", "day"):
        if args.from_list:
            sel = [Path(p) for p in open(args.from_list).read().split()]
        else:
            rows = [(p, mean_luma(np.asarray(Image.open(p).convert("RGB").reduce(4)))) for p in paths]
            with open(out / "luma.csv", "w", newline="") as f:
                csv.writer(f).writerows([(str(p), f"{l:.4f}") for p, l in rows])
            sel = [p for p, l in rows if (l < args.tau) == (args.mode == "night")]
            (out / f"{args.mode}_list.txt").write_text("\n".join(map(str, sel)))
            if args.mode == "night":
                contact_sheets(sel, out)
                print("Inspect contact_*.jpg, edit night_list.txt, then re-run with --from-list.")
        to_split(sel, out)
    elif args.mode == "syn":
        for lv in SEVERITY_LEVELS:
            to_split(paths, out / f"L{lv}", darksim_tf(level=lv, seed=args.seed))
    elif args.mode == "alt":
        to_split(paths, out, alt_tf(args.seed))
    elif args.mode == "augtrain":
        # Clean images + DarkSim copies (with prob aug-prob) for baseline (b) and DAZE+FT.
        # The clean images are referenced in place (no copy); only the DarkSim copies are written.
        random.seed(args.seed)
        dark = [p for p in paths if random.random() < args.aug_prob]
        to_split(dark, out / "dark", darksim_tf(seed=args.seed))
        import yaml
        from daze.splits import VISDRONE_NAMES
        clean_dir = Path(args.src[0]).resolve()
        cfg = {"path": str(out.resolve()), "train": [str(clean_dir), str((out / "dark" / "images").resolve())],
               # validate on the real VisDrone val split (not on training images)
               "val": str((clean_dir.parents[1] / "VisDrone2019-DET-val" / "images").resolve()),
               "names": {i: n for i, n in enumerate(VISDRONE_NAMES)}}
        yaml.safe_dump(cfg, open(out / "train.yaml", "w"), sort_keys=False)
        print(f"clean {len(paths)} + dark {len(dark)} -> {out / 'train.yaml'}")


if __name__ == "__main__":
    main()
