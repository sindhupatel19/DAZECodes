"""Train the DAZE enhancer (paper Alg. 1). Every ablation is a CLI flag.

Examples
  # full DAZE (default config, grey rows in the ablation tables)
  python train_enhancer.py --data datasets/VisDrone/VisDrone2019-DET-train/images \
      --det runs/detect/yolo11n_visdrone/weights/best.pt --out runs/daze/yolo11n_s0 --seed 0

  # Zero-DCE++ retrained on our data (Zero-DCE++^dagger baseline): no OFC
  python train_enhancer.py ... --lam 0 --out runs/daze/zdcepp_dagger

  # Global FC (beta=0), feature levels, DarkSim components, capacity:
  python train_enhancer.py ... --beta 0
  python train_enhancer.py ... --levels neck_p3
  python train_enhancer.py ... --no-illum --no-cast
  python train_enhancer.py ... --channels 16 --iters 4 --scale 8
  # Loss replacements (Table abl-loss bottom rows):
  python train_enhancer.py ... --task-loss pixel_l1   |   --task-loss vgg   |   --task-loss detloss
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from daze.darksim import DarkSimConfig, darksim
from daze.data import DaytimeCrops, collate
from daze.enhancer import CurveEnhancer, count_params
from daze.losses import ZeroReferenceLoss, ofc_loss


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True, help="dir of daytime training images (YOLO layout)")
    a.add_argument("--det", help="frozen detector weights (.pt) used for L_ofc")
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--epochs", type=int, default=50)
    a.add_argument("--bs", type=int, default=16)
    a.add_argument("--crop", type=int, default=640)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--wd", type=float, default=1e-4)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--min-luma", type=float, default=0.20)
    # loss
    a.add_argument("--lam", type=float, default=1.0, help="weight of task loss (0 = Zero-DCE++ only)")
    a.add_argument("--beta", type=float, default=4.0, help="object emphasis (0 = global FC)")
    a.add_argument("--levels", default="neck",
                   choices=["neck", "neck_p3", "neck_p4", "neck_p5", "neck_p3p4", "backbone", "both", "head"])
    a.add_argument("--task-loss", default="ofc", choices=["ofc", "pixel_l1", "vgg", "detloss"])
    a.add_argument("--w-spa", type=float, default=1.0)
    a.add_argument("--w-exp", type=float, default=10.0)
    a.add_argument("--w-col", type=float, default=5.0)
    a.add_argument("--w-tv", type=float, default=1600.0)
    a.add_argument("--exp-level", type=float, default=0.6, help="target patch brightness of the exposure loss")
    # enhancer capacity
    a.add_argument("--channels", type=int, default=32)
    a.add_argument("--iters", type=int, default=8)
    a.add_argument("--scale", type=int, default=4)
    # DarkSim switches
    a.add_argument("--no-linearize", action="store_true")
    a.add_argument("--no-illum", action="store_true")
    a.add_argument("--no-cast", action="store_true")
    a.add_argument("--no-noise", action="store_true")
    a.add_argument("--no-quantize", action="store_true")
    a.add_argument("--amp", action="store_true", help="mixed precision for the detector pass")
    return a.parse_args()


class VGGFeatures(torch.nn.Module):
    """VGG-16 relu1_2..relu4_3 perceptual features (ablation only)."""

    def __init__(self, device):
        super().__init__()
        import torchvision
        vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1").features[:23].to(device).eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg, self.taps = vgg, {3, 8, 15, 22}
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, x):
        x, out = (x - self.mean) / self.std, []
        for i, m in enumerate(self.vgg):
            x = m(x)
            if i in self.taps:
                out.append(x)
        return out


def main():
    args = parse()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=2)

    ds_cfg = DarkSimConfig(linearize=not args.no_linearize, illumination_field=not args.no_illum,
                           color_cast=not args.no_cast, noise=not args.no_noise,
                           quantize=not args.no_quantize)
    # per-image mean luma is cached next to the data so repeated runs skip the scan
    luma_file = Path(args.data).parent / "luma_cache.json"
    luma = json.loads(luma_file.read_text()) if luma_file.exists() else None
    if luma is None and args.min_luma > 0:
        from PIL import Image
        from daze.data import list_images, mean_luma
        luma = {str(p): mean_luma(np.asarray(Image.open(p).convert("RGB").reduce(4))) for p in list_images(args.data)}
        luma_file.write_text(json.dumps(luma))
    ds = DaytimeCrops(args.data, crop=args.crop, min_luma=args.min_luma, cache_luma=luma)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)

    enh = CurveEnhancer(args.channels, args.iters, args.scale).to(dev)
    print(f"[enhancer] params = {count_params(enh)}")
    zr = ZeroReferenceLoss(args.w_spa, args.w_exp, args.w_col, args.w_tv, exp_level=args.exp_level).to(dev)

    det = vgg = None
    if args.lam > 0 and args.task_loss in ("ofc", "detloss"):
        assert args.det, "--det is required for ofc/detloss"
        from daze.detector_features import FrozenDetector
        det = FrozenDetector(args.det, levels=args.levels, device=dev)
        print(f"[detector] feature layers = {det.indices}")
    if args.lam > 0 and args.task_loss == "vgg":
        vgg = VGGFeatures(dev)

    opt = torch.optim.Adam(enh.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total_steps)))
    g = torch.Generator(device=dev); g.manual_seed(args.seed)

    log = open(out / "log.jsonl", "a")
    step = 0
    for ep in range(args.epochs):
        enh.train(); t0 = time.time()
        for x, mask, bidx, cls, xywhn in dl:
            x, mask = x.to(dev, non_blocking=True), mask.to(dev, non_blocking=True)
            with torch.no_grad():
                xd = darksim(x, ds_cfg, g=g)
            y, A = enh(xd)
            l_zr, terms = zr(xd, y, A)
            l_task = torch.zeros((), device=dev)
            if args.lam > 0:
                if args.task_loss == "ofc":
                    with torch.autocast("cuda", enabled=args.amp and dev == "cuda"):
                        with torch.no_grad():
                            fc = [f.detach() for f in det.forward_all(x)]
                        fe = det.forward_all(y)
                    l_task = ofc_loss(fe, fc, mask, beta=args.beta)
                elif args.task_loss == "pixel_l1":
                    l_task = F.l1_loss(y, x)
                elif args.task_loss == "vgg":
                    with torch.no_grad():
                        fc = vgg(x)
                    l_task = sum(F.l1_loss(a, b) for a, b in zip(vgg(y), fc)) / len(fc)
                elif args.task_loss == "detloss":
                    l_task = det.detection_loss(y, bidx.to(dev), cls.to(dev), xywhn.to(dev))
            loss = l_zr + args.lam * l_task
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enh.parameters(), 0.1)
            opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                rec = dict(ep=ep, step=step, loss=loss.item(), task=float(l_task),
                           **{k: float(v) for k, v in terms.items()})
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rec)
        torch.save({"model": enh.state_dict(), "cfg": dict(channels=args.channels, iters=args.iters,
                    scale=args.scale)}, out / "enhancer.pt")
        print(f"epoch {ep} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
