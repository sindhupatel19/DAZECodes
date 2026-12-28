"""NIQE of enhanced VD-Night-Real images (Table 'niqe' and the NIQE column of the loss ablation).

Images are resized so that the long side is 640 px (the detector input size), enhanced on the GPU with
the same registry used for detection, and scored with pyiqa's NIQE.

  python niqe_eval.py --enh none zerodcepp sci daze:../runs/daze/y11n_s0/enhancer.pt --csv ../results/niqe.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from daze.enh_registry import get_enhancer  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--enh", nargs="+", required=True)
    a.add_argument("--tags", nargs="*")
    a.add_argument("--split", default=str(Path(__file__).resolve().parents[1] / "splits" / "VD-Night-Real" / "images"))
    a.add_argument("--csv", required=True)
    args = a.parse_args()
    import pyiqa
    niqe = pyiqa.create_metric("niqe", device="cuda")
    files = sorted(Path(args.split).iterdir())
    new = not Path(args.csv).exists()
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["tag", "enh", "NIQE", "std", "n"])
        for k, spec in enumerate(args.enh):
            enh = get_enhancer(spec)
            vals = []
            for p in files:
                img = Image.open(p).convert("RGB")
                s = 640 / max(img.size)
                img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
                x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1)[None].float().div(255).cuda()
                with torch.no_grad():
                    y = x if enh is None else enh(x)
                    vals.append(float(niqe(y.clamp(0, 1))))
            tag = args.tags[k] if args.tags else spec
            w.writerow([tag, spec, f"{np.mean(vals):.3f}", f"{np.std(vals):.3f}", len(vals)]); f.flush()
            print(tag, f"NIQE={np.mean(vals):.3f}")


if __name__ == "__main__":
    main()
