"""Apply an enhancer to an evaluation split, producing a new YOLO split + yaml.

  # DAZE / Zero-DCE++^dagger (our checkpoints)
  python enhance_split.py --split splits/VD-Night-Real --enhancer runs/daze/yolo11n_s0/enhancer.pt --out enh/daze/VD-Night-Real
  # with luminance gating (Table abl-daytime)
  python enhance_split.py ... --gate 0.35
  # CLAHE
  python enhance_split.py --split splits/VD-Night-Real --method clahe --out enh/clahe/VD-Night-Real
  # Any third-party method (LIME, SCI, RUAS, EnlightenGAN, PairLIE, Retinexformer, official Zero-DCE/++):
  # run its official code on <split>/images, then wrap its output folder:
  python enhance_split.py --split splits/VD-Night-Real --from-folder sci_outputs/ --out enh/sci/VD-Night-Real
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from daze.data import list_images
from daze.enhancer import CurveEnhancer, GatedEnhancer
from daze.splits import copy_label, write_yaml


def load_enhancer(path, device):
    ck = torch.load(path, map_location=device)
    m = CurveEnhancer(**ck["cfg"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m


def clahe(arr):
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", required=True)
    a.add_argument("--out", required=True)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--enhancer")
    g.add_argument("--method", choices=["clahe", "identity"])
    g.add_argument("--from-folder")
    a.add_argument("--gate", type=float, default=None)
    args = a.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    src = sorted(list_images(Path(args.split) / "images"))
    out_img = Path(args.out) / "images"; out_img.mkdir(parents=True, exist_ok=True)

    model = None
    if args.enhancer:
        model = load_enhancer(args.enhancer, dev)
        if args.gate is not None:
            model = GatedEnhancer(model, args.gate).eval()
    ext_map = {}
    if args.from_folder:
        ext_map = {p.stem: p for p in list_images(args.from_folder)}

    for p in src:
        dst = out_img / (p.stem + ".png")
        if args.from_folder:
            q = ext_map.get(p.stem)
            if q is None:
                raise FileNotFoundError(f"{p.stem} missing in {args.from_folder}")
            im = Image.open(q).convert("RGB")
            ref = Image.open(p)
            if im.size != ref.size:  # some methods pad/crop to multiples of 8/16
                im = im.resize(ref.size, Image.BICUBIC)
            im.save(dst)
        else:
            arr = np.asarray(Image.open(p).convert("RGB"))
            if args.method == "clahe":
                y = clahe(arr)
            elif args.method == "identity":
                y = arr
            else:
                x = torch.from_numpy(arr).permute(2, 0, 1)[None].float().div(255).to(dev)
                with torch.no_grad():
                    y = model(x)
                    y = y[0] if isinstance(y, tuple) else y
                y = (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(y).save(dst)
        copy_label(p, dst)
    print("wrote", write_yaml(args.out))


if __name__ == "__main__":
    main()
