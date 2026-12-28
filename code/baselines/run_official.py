"""Run an official pretrained low-light enhancer on a folder of images (one method per process).

  python baselines/run_official.py --method zerodce --inp splits/VD-Night-Real/images --out enh_raw/zerodce/VD-Night-Real

Methods and the official settings reproduced here (from each repository's test script):
  zerodce       Zero-DCE  (Li-Chongyi/Zero-DCE, snapshots/Epoch99.pth)
  zerodcepp     Zero-DCE++ (Li-Chongyi/Zero-DCE_extension, Epoch99.pth, scale_factor=12)
  sci           SCI (vis-opt-group/SCI, CVPR/weights/medium.pt = repository default)
  ruas          RUAS (KarelZhang/RUAS, ckpt/upe.pt = repository default, output u_list[-2])
  pairlie       PairLIE (zhenqifu/PairLIE, weights/PairLIE.pth, I = L^0.2 * R)
  retinexformer Retinexformer (caiyuanhao1998/Retinexformer, LOL_v1.pth, reflect-pad to multiple of 4)
  enlightengan  EnlightenGAN (ONNX export of the official weights, arsenyinfo/EnlightenGAN-inference)
  lime          LIME re-implementation (baselines/lime.py)
  clahe         CLAHE on the L channel of Lab (clip 2.0, 8x8 tiles)
Images are padded (reflect) to the size each network requires and cropped back, so outputs keep the
input resolution. Writes PNGs with the input stem.
"""
import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

TP = Path(__file__).resolve().parents[2] / "third_party"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REPO_MODULES = ("model", "net", "net.net", "operations", "genotypes", "loss", "utils")


def _repo(path):
    # Several repositories use the same top-level module names (e.g. 'model'); drop modules and paths
    # left by a previously loaded repository so that each method imports its own code.
    for name in REPO_MODULES:
        sys.modules.pop(name, None)
    sys.path[:] = [p for p in sys.path if not str(p).startswith(str(TP))]
    sys.path.insert(0, str(path))
    os.chdir(path)  # some repos load weights with relative paths


def pad_to(x, m):
    h, w = x.shape[-2:]
    ph, pw = (-h) % m, (-w) % m
    return (F.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x), (h, w)


def load(method):
    if method == "zerodce":
        _repo(TP / "Zero-DCE" / "Zero-DCE_code")
        import model
        net = model.enhance_net_nopool().to(DEV).eval()
        net.load_state_dict(torch.load("snapshots/Epoch99.pth", map_location=DEV))
        return lambda x: net(x)[1], 1, net
    if method == "zerodcepp":
        _repo(TP / "Zero-DCE_extension" / "Zero-DCE++")
        import model
        net = model.enhance_net_nopool(12).to(DEV).eval()
        net.load_state_dict(torch.load("snapshots_Zero_DCE++/Epoch99.pth", map_location=DEV))
        return lambda x: net(x)[0], 12, net
    if method == "sci":
        _repo(TP / "SCI" / "CVPR")
        from model import Finetunemodel
        net = Finetunemodel("./weights/medium.pt").to(DEV).eval()
        return lambda x: net(x)[1], 1, net
    if method == "ruas":
        _repo(TP / "RUAS")
        from model import Network
        net = Network().to(DEV).eval()
        net.load_state_dict(torch.load("./ckpt/upe.pt", map_location=DEV))
        return lambda x: net(x)[0][-2], 1, net
    if method == "pairlie":
        _repo(TP / "PairLIE")
        from net.net import net as PairNet
        net = PairNet().to(DEV).eval()
        net.load_state_dict(torch.load("weights/PairLIE.pth", map_location=DEV))

        def f(x):
            L, R, _ = net(x)
            return torch.pow(L, 0.2) * R
        return f, 1, net
    if method == "retinexformer":
        arch = _import(TP / "Retinexformer" / "basicsr" / "models" / "archs" / "RetinexFormer_arch.py", "rf_arch")
        net = arch.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2]).to(DEV).eval()
        ck = torch.load(TP / "Retinexformer" / "pretrained_weights" / "LOL_v1.pth", map_location=DEV)
        net.load_state_dict(ck["params"])
        return lambda x: net(x), 4, net
    raise ValueError(method)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--method", required=True)
    a.add_argument("--inp", required=True)
    a.add_argument("--out", required=True)
    args = a.parse_args()
    inp, out = Path(args.inp).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in inp.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
    todo = [p for p in files if not (out / (p.stem + ".png")).exists()]
    print(f"{args.method}: {len(todo)}/{len(files)} images to process")

    t0 = time.time()
    if args.method in ("lime", "clahe", "enlightengan"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if args.method == "lime":
            from lime import lime
            fn = lambda arr: (lime(arr.astype(np.float32) / 255.0) * 255).round().astype(np.uint8)
        elif args.method == "clahe":
            import cv2

            def fn(arr):
                lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
                lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            sys.path.insert(0, str(TP / "EnlightenGAN-inference"))
            from enlighten_inference import EnlightenOnnxModel
            m = EnlightenOnnxModel(providers=["CPUExecutionProvider"])
            fn = m.predict
        for p in todo:
            Image.fromarray(fn(np.asarray(Image.open(p).convert("RGB")))).save(out / (p.stem + ".png"))
    else:
        f, mult, net = load(args.method)
        print("params:", sum(q.numel() for q in net.parameters()))
        with torch.no_grad():
            for p in todo:
                x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB"))).permute(2, 0, 1)[None].float().div(255).to(DEV)
                xp, (h, w) = pad_to(x, mult)
                y = f(xp)[..., :h, :w].clamp(0, 1)
                arr = (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                Image.fromarray(arr).save(out / (p.stem + ".png"))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
