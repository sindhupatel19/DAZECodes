"""Uniform enhancer interface: get_enhancer(spec) -> callable(B,3,H,W float in [0,1], on GPU) -> same shape.

spec:
  none                       identity
  daze:<ckpt.pt>             our curve enhancer checkpoint (train_enhancer.py)
  daze:<ckpt.pt>@gate=0.35   with luminance gating
  zerodce | zerodcepp | sci | ruas | pairlie | retinexformer   official pretrained models (baselines/run_official.py)
  lime | clahe | enlightengan                                  non-torch methods, applied per image on CPU
Enhancement is applied to the letterboxed detector input (long side 640), i.e. exactly what the
detector sees in deployment.
"""
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]


def _pad_apply(fn, x, mult):
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    return fn(xp)[..., :h, :w]


def get_enhancer(spec, device="cuda"):
    if spec in (None, "", "none"):
        return None
    if spec.startswith("daze:"):
        path, _, opt = spec[5:].partition("@")
        from daze.enhancer import CurveEnhancer, GatedEnhancer
        ck = torch.load(path, map_location=device)
        m = CurveEnhancer(**ck["cfg"]).to(device).eval(); m.load_state_dict(ck["model"])
        if opt.startswith("gate="):
            g = GatedEnhancer(m, float(opt[5:])).eval()
            return lambda x: g(x)
        return lambda x: m(x)[0]
    if spec in ("zerodce", "zerodcepp", "sci", "ruas", "pairlie", "retinexformer"):
        sys.path.insert(0, str(CODE / "baselines"))
        import run_official
        cwd = os.getcwd()
        with contextlib.redirect_stdout(io.StringIO()):
            f, mult, net = run_official.load(spec)
        os.chdir(cwd)
        return lambda x: _pad_apply(f, x, mult).clamp(0, 1)
    if spec in ("lime", "clahe", "enlightengan"):
        if spec == "lime":
            sys.path.insert(0, str(CODE / "baselines"))
            from lime import lime
            npf = lambda a: (lime(a.astype(np.float32) / 255.0) * 255).round().astype(np.uint8)
        elif spec == "clahe":
            import cv2

            def npf(a):
                lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
                lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            sys.path.insert(0, str(CODE.parent / "third_party" / "EnlightenGAN-inference"))
            from enlighten_inference import EnlightenOnnxModel
            npf = EnlightenOnnxModel(providers=["CPUExecutionProvider"]).predict

        def f(x):
            out = []
            for img in x:
                a = (img.permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
                out.append(torch.from_numpy(npf(a)).permute(2, 0, 1).float() / 255.0)
            return torch.stack(out).to(x.device)
        return f
    raise ValueError(spec)
