"""Parameters, GFLOPs and latency of every compared method on this machine (Table 'efficiency').

Latency: batch 1, 640x640 input, FP32 (the GTX 1060 is a Pascal GPU without fast FP16), 100 warm-up runs,
then the mean of 500 timed runs with CUDA synchronisation. Non-PyTorch methods (CLAHE, LIME, EnlightenGAN
ONNX) run on the CPU and are timed per image over 20 runs.

  python bench_all.py --det ../runs/detect/runs/detect/yolo11n_day/weights/best.pt --daze ../runs/daze/y11n_s0/enhancer.pt \
      --e2e yola=../runs/detect/yola_y11n/weights/best.pt ... --csv ../results/efficiency.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daze.e2e  # noqa: E402,F401
from daze.enh_registry import get_enhancer  # noqa: E402

DEV = "cuda"


def gflops(fn, x):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x)
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def lat(fn, x, warm=100, runs=500):
    for _ in range(warm):
        fn(x)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(runs):
        fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1e3


def nparams(obj):
    return sum(p.numel() for p in obj.parameters()) if hasattr(obj, "parameters") else ""


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--det", required=True)
    a.add_argument("--daze", required=True)
    a.add_argument("--e2e", nargs="*", default=[])
    a.add_argument("--csv", required=True)
    args = a.parse_args()
    from ultralytics import YOLO
    x = torch.rand(1, 3, 640, 640, device=DEV)
    det = YOLO(args.det).model.to(DEV).float().eval()
    rows = []
    t_det = lat(lambda z: det(z), x)
    rows.append(["YOLO11n only", nparams(det), f"{gflops(lambda z: det(z), x):.3f}", f"{t_det:.2f}", "", "GPU"])

    # torch enhancers (params of the enhancer only)
    import contextlib, io, os
    sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))
    import run_official
    cwd = os.getcwd()
    for m in ["zerodce", "zerodcepp", "ruas", "sci", "pairlie", "retinexformer"]:
        with contextlib.redirect_stdout(io.StringIO()):
            f, mult, net = run_official.load(m)
        os.chdir(cwd)
        e = get_enhancer(m)
        te = lat(e, x, 20, 100) if m == "retinexformer" else lat(e, x)
        both = lat(lambda z: det(e(z)), x, 20, 100) if m == "retinexformer" else lat(lambda z: det(e(z)), x)
        rows.append([m, nparams(net), f"{gflops(e, x):.3f}", f"{te:.2f}", f"{both:.2f}", "GPU"])
    from daze.enhancer import CurveEnhancer
    ck = torch.load(args.daze, map_location=DEV)
    enh = CurveEnhancer(**ck["cfg"]).to(DEV).eval(); enh.load_state_dict(ck["model"])
    e = lambda z: enh(z)[0]
    rows.append(["DAZE", nparams(enh), f"{gflops(e, x):.3f}", f"{lat(e, x):.2f}", f"{lat(lambda z: det(e(z)), x):.2f}", "GPU"])

    # CPU methods
    for m in ["clahe", "lime", "enlightengan"]:
        e = get_enhancer(m)
        xc = x.clone()
        e(xc)
        t = time.perf_counter()
        for _ in range(20):
            e(xc)
        tc = (time.perf_counter() - t) / 20 * 1e3
        rows.append([m, "", "", f"{tc:.1f}", f"{tc + t_det:.1f}", "CPU (enhancer)"])

    # end-to-end models (front-end + detector)
    for spec in args.e2e:
        name, path = spec.split("=", 1)
        m = YOLO(path).model.to(DEV).float().eval()
        rows.append([name, nparams(m), f"{gflops(lambda z: m(z), x):.3f}", "", f"{lat(lambda z: m(z), x):.2f}", "GPU"])

    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "params", "GFLOPs", "enhancer_ms", "end_to_end_ms", "device"])
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
