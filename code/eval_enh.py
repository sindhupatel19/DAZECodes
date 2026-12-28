"""Evaluate a detector (optionally behind an enhancer) on one or more splits; append rows to a CSV.

  python eval_enh.py --weights runs/detect/yolo11n_day/weights/best.pt --enh daze:runs/daze/y11n_s0/enhancer.pt \
      --data splits/VD-Night-Real/data.yaml splits/VD-Dark-Alt/data.yaml --tag "DAZE s0" --csv results/main.csv

Enhancement is applied on the GPU to the letterboxed validation batch (see daze/enh_registry.py).
Columns: tag, weights, enh, split, images, boxes, mAP50, mAP50-95, AP50 per class, seconds.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultralytics import YOLO  # noqa: E402
from ultralytics.models.yolo.detect import DetectionValidator  # noqa: E402

from daze.enh_registry import get_enhancer  # noqa: E402
import daze.e2e  # noqa: E402,F401  (needed to unpickle FrontDetectionModel checkpoints)


class EnhValidator(DetectionValidator):
    enh = None

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if EnhValidator.enh is not None:
            with torch.no_grad():
                batch["img"] = EnhValidator.enh(batch["img"].float()).to(batch["img"].dtype)
        return batch


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--weights", required=True)
    a.add_argument("--enh", default="none")
    a.add_argument("--data", nargs="+", required=True)
    a.add_argument("--tag", required=True)
    a.add_argument("--csv", required=True)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--classes", type=int, nargs="*", default=None)
    args = a.parse_args()

    EnhValidator.enh = get_enhancer(args.enh)
    model = YOLO(args.weights)
    names = list(model.names.values())
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(args.csv).exists()
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["tag", "weights", "enh", "split", "images", "boxes", "mAP50", "mAP50-95"]
                       + [f"AP50_{n}" for n in names] + ["seconds"])
        for d in args.data:
            t0 = time.time()
            # max_det=1000: VisDrone images contain up to 902 objects (Ultralytics default 300 would cap recall)
            m = model.val(data=d, imgsz=640, batch=args.batch, half=False, plots=False, verbose=False,
                          classes=args.classes, validator=EnhValidator, workers=2, max_det=1000)
            per = {int(c): ap for c, ap in zip(m.box.ap_class_index, m.box.ap50)}
            nt = getattr(m, "nt_per_class", None)
            boxes = int(nt.sum()) if nt is not None else ""
            split = Path(d).parent.name if Path(d).name == "data.yaml" else Path(d).stem
            img_dir = Path(d).parent / "images"
            n_img = sum(1 for _ in img_dir.iterdir()) if img_dir.exists() else ""
            row = [args.tag, args.weights, args.enh, split, n_img, boxes,
                   f"{m.box.map50 * 100:.2f}", f"{m.box.map * 100:.2f}"] + \
                  [f"{per[i] * 100:.2f}" if i in per else "" for i in range(len(names))] + [f"{time.time() - t0:.0f}"]
            w.writerow(row); f.flush()
            print(row[:8])


if __name__ == "__main__":
    main()
