"""Paired image-level bootstrap confidence intervals for mAP50 / mAP50-95 (and differences to a reference).

Each method is evaluated once; the per-image detection statistics (tp matrix, confidences, classes,
targets) recorded by the Ultralytics validator are kept. B bootstrap replicates resample images with
replacement; the same image indices are used for every method so that differences are paired.

  python bootstrap_ci.py --weights ../weights/visdrone/yolo11n.pt --ref none \
      --methods none=none t4_s0=daze:../runs/daze/t4_lam10_lvl04/enhancer.pt ... \
      --data ../splits/VD-Night-Test/data.yaml --B 1000 --csv ../results/bootstrap_ci.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.metrics import Metric, ap_per_class  # noqa: E402

import daze.e2e  # noqa: E402,F401
from daze.enh_registry import get_enhancer  # noqa: E402
from eval_enh import EnhValidator  # noqa: E402

CAPTURE = []


class CaptureValidator(EnhValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        orig = self.metrics.update_stats

        def update_stats(stat):
            CAPTURE.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stat.items()
                            if k in ("tp", "conf", "pred_cls", "target_cls", "im_name")})
            orig(stat)
        self.metrics.update_stats = update_stats


def per_image(weights, spec, data, batch):
    CAPTURE.clear()
    EnhValidator.enh = get_enhancer(spec)
    YOLO(weights).val(data=data, imgsz=640, batch=batch, half=False, plots=False, verbose=False,
                      validator=CaptureValidator, workers=2, max_det=1000)
    by_name = {}
    for s in CAPTURE:
        by_name[str(s["im_name"])] = {k: np.asarray(s[k]) for k in ("tp", "conf", "pred_cls", "target_cls")}
    return by_name


def map_of(stats_list, nc):
    cat = {k: np.concatenate([s[k] for s in stats_list], 0) for k in ("tp", "conf", "pred_cls", "target_cls")}
    if cat["tp"].size == 0:
        return 0.0, 0.0
    res = ap_per_class(cat["tp"], cat["conf"], cat["pred_cls"], cat["target_cls"])[2:]
    m = Metric(); m.nc = nc; m.update(res)
    return m.map50 * 100, m.map * 100


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--weights", required=True)
    a.add_argument("--methods", nargs="+", required=True, help="name=spec")
    a.add_argument("--ref", default="none")
    a.add_argument("--data", nargs="+", required=True)
    a.add_argument("--B", type=int, default=1000)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--csv", required=True)
    args = a.parse_args()
    nc = len(YOLO(args.weights).names)
    methods = [m.split("=", 1) for m in args.methods]
    new = not Path(args.csv).exists()
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["split", "method", "metric", "value", "ci_lo", "ci_hi", "diff_vs_ref", "diff_lo", "diff_hi",
                        "p_diff_gt0", "B", "images"])
        for d in args.data:
            split = Path(d).parent.name
            stats = {}
            for name, spec in methods:
                b = 1 if spec == "retinexformer" else args.batch
                stats[name] = per_image(args.weights, spec, d, b)
                print(split, name, "captured", len(stats[name]), "images", flush=True)
            names = sorted(set.intersection(*[set(s) for s in stats.values()]))
            rng = np.random.default_rng(args.seed)
            idx = [rng.integers(0, len(names), len(names)) for _ in range(args.B)]
            boot, full = {}, {}
            for name, _ in methods:
                lst = [stats[name][n] for n in names]
                full[name] = map_of(lst, nc)
                boot[name] = np.array([map_of([lst[i] for i in ix], nc) for ix in idx])  # (B, 2)
            for name, _ in methods:
                for k, metric in enumerate(("mAP50", "mAP50-95")):
                    lo, hi = np.percentile(boot[name][:, k], [2.5, 97.5])
                    diff = boot[name][:, k] - boot[args.ref][:, k]
                    dlo, dhi = np.percentile(diff, [2.5, 97.5])
                    row = [split, name, metric, f"{full[name][k]:.2f}", f"{lo:.2f}", f"{hi:.2f}",
                           f"{full[name][k] - full[args.ref][k]:+.2f}", f"{dlo:+.2f}", f"{dhi:+.2f}",
                           f"{(diff > 0).mean():.3f}", args.B, len(names)]
                    w.writerow(row); f.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
