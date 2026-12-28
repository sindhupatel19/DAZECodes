"""End-to-end low-light detection baselines re-implemented as front-ends of an Ultralytics YOLO detector.

Each front-end maps an RGB image in [0,1] to an image-like tensor that is fed to the unchanged YOLO
network, and is trained jointly with the YOLO detection loss. The original implementations target other
detectors/frameworks (IA-YOLO: YOLOv3/TensorFlow; PE-YOLO: YOLOv3; FeatEnHancer and YOLA:
mmdetection), so the modules below follow the published architectures as closely as a front-end
formulation allows; simplifications are noted per class. The final layer of every front-end is
initialised so that the module starts as (close to) the identity, which preserves the COCO-pretrained
detector at the start of training.

  python -m daze.e2e --front yola --data <yaml> --epochs 100 --name yola_y11n
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel


# ----------------------------------------------------------------------------- helpers
def tanh_range(x, lo, hi):
    return lo + (hi - lo) * (torch.tanh(x) + 1) / 2


def gaussian_kernel(k=5, sigma=1.0, ch=3, device=None):
    ax = torch.arange(k, device=device, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(ch, 1, k, k).contiguous()


def blur(x, k=5, sigma=1.0):
    w = gaussian_kernel(k, sigma, x.shape[1], x.device).to(x.dtype)
    return F.conv2d(F.pad(x, [k // 2] * 4, mode="reflect"), w, groups=x.shape[1])


def lum(x):
    return 0.27 * x[:, 0:1] + 0.67 * x[:, 1:2] + 0.06 * x[:, 2:3]


# ----------------------------------------------------------------------------- IA-YOLO
class IAYOLOFront(nn.Module):
    """IA-YOLO (Liu et al., AAAI 2022): CNN-PP predicts the hyper-parameters of a differentiable image
    processing (DIP) module. DIP filters: white balance, gamma, tone curve (8 segments), contrast, sharpen,
    with the parameter ranges of the official code. The defog filter is omitted (no fog in the data)."""

    def __init__(self):
        super().__init__()
        ch = [3, 16, 32, 32, 32, 32]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        self.cnn = nn.Sequential(*layers)  # 256 -> 8x8x32
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(8 * 8 * 32, 64), nn.LeakyReLU(0.2, inplace=True), nn.Linear(64, 14))
        nn.init.zeros_(self.fc[-1].weight); nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x):
        p = self.fc(self.cnn(F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)))
        b = x.shape[0]
        # white balance (luminance-preserving gains)
        g = torch.exp(tanh_range(p[:, 0:3], -0.5, 0.5))
        g = g / (1e-5 + 0.27 * g[:, 0:1] + 0.67 * g[:, 1:2] + 0.06 * g[:, 2:3])
        x = x * g.view(b, 3, 1, 1)
        # gamma
        gam = torch.exp(tanh_range(p[:, 3:4], -math.log(3), math.log(3))).view(b, 1, 1, 1)
        x = x.clamp(1e-5, 1) ** gam
        # tone curve, 8 segments
        t = tanh_range(p[:, 4:12], 0.5, 2.0).view(b, 8, 1, 1, 1)
        L = 8
        segs = torch.stack([(L * x - j).clamp(0, 1) for j in range(L)], 1)  # (b,8,3,h,w)
        x = (segs * t).sum(1) / t.sum(1)
        # contrast
        a = torch.tanh(p[:, 12:13]).view(b, 1, 1, 1)
        l = lum(x).clamp(1e-5, 1)
        enh = x / l * (0.5 - 0.5 * torch.cos(math.pi * l))
        x = (1 - a) * x + a * enh
        # sharpen (unsharp mask)
        s = tanh_range(p[:, 13:14], 0.0, 1.0).view(b, 1, 1, 1)
        x = x + s * (x - blur(x, 13, 5.0))
        return x.clamp(0, 1)


# ----------------------------------------------------------------------------- PE-YOLO
class DPM(nn.Module):
    """Detail processing module: context branch (convs + global-context gating) and edge branch (Sobel-
    initialised depthwise convs), fused by 1x1 conv and added to the pyramid band."""

    def __init__(self, c=32):
        super().__init__()
        self.inp = nn.Conv2d(3, c, 3, 1, 1)
        self.ctx = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2, True), nn.Conv2d(c, c, 3, 1, 1))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1), nn.Sigmoid())
        self.edge = nn.Conv2d(c, 2 * c, 3, 1, 1, groups=c, bias=False)
        sob = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]])
        with torch.no_grad():
            self.edge.weight[0::2, 0] = sob; self.edge.weight[1::2, 0] = sob.t()
        self.out = nn.Conv2d(3 * c, 3, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, band):
        f = F.leaky_relu(self.inp(band), 0.2)
        c = self.ctx(f) * self.gate(f)
        return band + self.out(torch.cat([c, self.edge(f)], 1))


class LEF(nn.Module):
    """Low-frequency enhancement filter: multi-scale pooled context (1,2,3,6) fused with the input."""

    def __init__(self, c=32):
        super().__init__()
        self.inp = nn.Conv2d(3, c, 3, 1, 1)
        self.sizes = (1, 2, 3, 6)
        self.red = nn.ModuleList([nn.Conv2d(c, c // 4, 1) for _ in self.sizes])
        self.out = nn.Conv2d(c + len(self.sizes) * (c // 4), 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, low):
        f = F.leaky_relu(self.inp(low), 0.2)
        h, w = f.shape[-2:]
        pools = [F.interpolate(r(F.adaptive_avg_pool2d(f, s)), size=(h, w), mode="bilinear", align_corners=False)
                 for s, r in zip(self.sizes, self.red)]
        return low + self.out(torch.cat([f] + pools, 1))


class PEYOLOFront(nn.Module):
    """PE-YOLO (Yin et al., ICANN 2023) pyramid enhancement network (PENet): Laplacian pyramid with 4
    levels; each high-frequency band is refined by a DPM, the low-frequency residual by an LEF, and the
    image is reconstructed."""

    def __init__(self, levels=4, c=32):
        super().__init__()
        self.levels = levels
        self.dpms = nn.ModuleList([DPM(c) for _ in range(levels - 1)])
        self.lef = LEF(c)

    def forward(self, x):
        cur, bands = x, []
        for _ in range(self.levels - 1):
            down = F.avg_pool2d(blur(cur), 2)
            up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
            bands.append(cur - up); cur = down
        out = self.lef(cur)
        for band, dpm in zip(reversed(bands), reversed(self.dpms)):
            out = F.interpolate(out, size=band.shape[-2:], mode="bilinear", align_corners=False) + dpm(band)
        return out.clamp(0, 1)


# ----------------------------------------------------------------------------- FeatEnHancer
class FEN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2, True), nn.Conv2d(c, c, 3, 1, 1),
                                  nn.LeakyReLU(0.2, True), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, f):
        return f + self.body(f)


class FeatEnHancerFront(nn.Module):
    """FeatEnHancer (Hashmi et al., ICCV 2023), simplified: hierarchical representations at full, 1/2 and
    1/4 resolution are enhanced by intra-scale feature-enhancement networks and fused by scale-aware
    attention (softmax weights over scales at each position). The original produces multi-scale features
    for the detector's backbone; here the fused representation is projected back to an image-like tensor
    so that the unmodified YOLO backbone can consume it."""

    def __init__(self, c=24):
        super().__init__()
        self.stem = nn.Conv2d(3, c, 3, 1, 1)
        self.d2 = nn.Conv2d(c, c, 3, 2, 1)
        self.d4 = nn.Conv2d(c, c, 3, 2, 1)
        self.fen = nn.ModuleList([FEN(c) for _ in range(3)])
        self.att = nn.Conv2d(3 * c, 3, 1)
        self.out = nn.Conv2d(c, 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        f1 = F.leaky_relu(self.stem(x), 0.2)
        f2 = F.leaky_relu(self.d2(f1), 0.2)
        f4 = F.leaky_relu(self.d4(f2), 0.2)
        f1, f2, f4 = self.fen[0](f1), self.fen[1](f2), self.fen[2](f4)
        size = f1.shape[-2:]
        up = [f1, F.interpolate(f2, size=size, mode="bilinear", align_corners=False),
              F.interpolate(f4, size=size, mode="bilinear", align_corners=False)]
        w = torch.softmax(self.att(torch.cat(up, 1)), 1)  # scale-aware attention
        fused = sum(w[:, i:i + 1] * up[i] for i in range(3))
        return (x + self.out(fused)).clamp(0, 1)


# ----------------------------------------------------------------------------- YOLA
class YOLAFront(nn.Module):
    """YOLA (Hong et al., NeurIPS 2024) illumination-invariant module (IIM): under a Lambertian model,
    log-domain differences between neighbouring pixels cancel the illumination term; IIM learns such
    difference operators as convolution kernels constrained to zero mean, applied to log(I). The resulting
    illumination-invariant features are fused with the image before the detector."""

    def __init__(self, k=8):
        super().__init__()
        self.k3 = nn.Parameter(torch.randn(k, 3, 3, 3) * 0.1)
        self.k5 = nn.Parameter(torch.randn(k, 3, 5, 5) * 0.1)
        self.fuse = nn.Sequential(nn.Conv2d(3 + 2 * k, 16, 3, 1, 1), nn.LeakyReLU(0.2, True), nn.Conv2d(16, 3, 3, 1, 1))
        nn.init.zeros_(self.fuse[-1].weight); nn.init.zeros_(self.fuse[-1].bias)

    @staticmethod
    def _zero_mean(w):
        return w - w.mean(dim=(1, 2, 3), keepdim=True)

    def forward(self, x):
        lg = torch.log(x.clamp_min(1e-3))
        f3 = F.conv2d(lg, self._zero_mean(self.k3), padding=1)
        f5 = F.conv2d(lg, self._zero_mean(self.k5), padding=2)
        inv = torch.tanh(torch.cat([f3, f5], 1))
        return (x + self.fuse(torch.cat([x, inv], 1))).clamp(0, 1)


# ----------------------------------------------------------------------------- DAZE (joint) front-end
class DAZEJointFront(nn.Module):
    """The DAZE curve enhancer, trained jointly with the detector (ablation 'Joint end-to-end')."""

    def __init__(self, init=None, frozen=False):
        super().__init__()
        from daze.enhancer import CurveEnhancer
        self.enh = CurveEnhancer()
        self.frozen = frozen  # True: DAZE+FT (only the detector is fine-tuned)
        if init:
            ck = torch.load(init, map_location="cpu")
            self.enh.load_state_dict(ck["model"])

    def forward(self, x):
        if self.frozen:
            with torch.no_grad():
                return self.enh(x)[0]
        return self.enh(x)[0]


FRONTS = {"iayolo": IAYOLOFront, "peyolo": PEYOLOFront, "featenhancer": FeatEnHancerFront, "yola": YOLAFront,
          "daze_joint": DAZEJointFront}


class FrontDetectionModel(DetectionModel):
    """DetectionModel with an image front-end applied before the first YOLO layer."""

    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True, front="yola", front_kwargs=None):
        super().__init__(cfg, ch, nc, verbose)
        self.front = FRONTS[front](**(front_kwargs or {}))
        self.front_name = front

    def _predict_once(self, x, profile=False, embed=None):
        if hasattr(self, "front"):  # absent during the stride-probing forward in __init__
            x = self.front(x)
        return super()._predict_once(x, profile, embed)


def make_trainer(front, front_kwargs=None, **overrides):
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import RANK

    class FrontTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = self.set_model_names_for_load(FrontDetectionModel(
                cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1,
                front=front, front_kwargs=front_kwargs))
            if weights:
                model.load(weights)
            return model

    return FrontTrainer(overrides=overrides)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--front", required=True, choices=list(FRONTS))
    a.add_argument("--front-init", default=None, help="daze_joint: initial enhancer checkpoint")
    a.add_argument("--front-frozen", action="store_true", help="daze_joint: keep the enhancer frozen (DAZE+FT)")
    a.add_argument("--lr0", type=float, default=None)
    a.add_argument("--model", default="yolo11n.pt")
    a.add_argument("--data", required=True)
    a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--name", required=True)
    a.add_argument("--project", default="runs/detect")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--cache", default="False")
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    kw = {"init": args.front_init, "frozen": args.front_frozen} if args.front == "daze_joint" else None
    extra = {"lr0": args.lr0} if args.lr0 else {}
    t = make_trainer(args.front, kw, model=args.model, data=args.data, epochs=args.epochs, batch=args.batch,
                     imgsz=640, workers=args.workers, cache={"False": False, "ram": "ram", "disk": "disk"}[args.cache],
                     seed=args.seed, project=args.project, name=args.name, exist_ok=True, resume=args.resume,
                     plots=False, max_det=1000, **extra)
    t.train()


if __name__ == "__main__":
    main()
