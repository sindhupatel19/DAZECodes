"""Frozen Ultralytics detector exposing multi-scale features via forward hooks.

Level presets (paper Table "abl-levels"):
  neck      -> inputs of the Detect head (strides 8/16/32), read from Detect.f
  neck_p3 / neck_p4 / neck_p5 / neck_p3p4 -> subsets of the above
  backbone  -> backbone stage outputs at strides 8/16/32 (auto-detected)
  both      -> backbone + neck
"""
import torch
import torch.nn as nn


def _backbone_indices(model, imgsz=256):
    """Last layer index producing strides 8, 16, 32 before the neck starts."""
    layers = model.model
    detect_from = set(layers[-1].f)
    first_neck = min(detect_from)  # conservative bound; backbone ends before upsampling
    for i, m in enumerate(layers):
        if isinstance(m, nn.Upsample):
            first_neck = min(first_neck, i)
            break
    shapes = {}
    hooks = [layers[i].register_forward_hook(
        lambda mod, inp, out, i=i: shapes.__setitem__(i, out.shape[-1]))
        for i in range(first_neck)]
    with torch.no_grad():
        model(torch.zeros(1, 3, imgsz, imgsz, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    idx = {}
    for i in sorted(shapes):
        stride = imgsz // shapes[i]
        if stride in (8, 16, 32):
            idx[stride] = i  # keep the last layer at each stride
    return [idx[8], idx[16], idx[32]]


class FrozenDetector(nn.Module):
    def __init__(self, weights, levels="neck", device="cuda"):
        super().__init__()
        from ultralytics import YOLO

        self.model = YOLO(weights).model.to(device).float().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        neck = list(self.model.model[-1].f)  # Detect head inputs, e.g. [16,19,22] for YOLO11
        presets = {
            "neck": neck,
            "neck_p3": neck[:1], "neck_p4": neck[1:2], "neck_p5": neck[2:],
            "neck_p3p4": neck[:2],
        }
        if levels in presets:
            self.indices = presets[levels]
        elif levels == "backbone":
            self.indices = _backbone_indices(self.model)
        elif levels == "both":
            self.indices = _backbone_indices(self.model) + neck
        elif levels == "head":
            self.indices = [len(self.model.model) - 1]
        else:
            raise ValueError(levels)
        self._feats = {}
        for i in self.indices:
            self.model.model[i].register_forward_hook(self._hook(i))

    def _hook(self, i):
        def fn(mod, inp, out):
            if i == len(self.model.model) - 1:
                # Detect head (Ultralytics 8.4): out = (decoded, {"boxes": (B,4*reg,A), "scores": (B,nc,A),
                # "feats": [P3,P4,P5]}). Raw box + class logits are regrouped into per-level maps.
                d = out[1] if isinstance(out, tuple) else out
                raw = torch.cat([d["boxes"], d["scores"]], 1)
                maps, k = [], 0
                for f in d["feats"]:
                    n = f.shape[2] * f.shape[3]
                    maps.append(raw[:, :, k:k + n].reshape(raw.shape[0], raw.shape[1], f.shape[2], f.shape[3]))
                    k += n
                self._feats[i] = maps
            else:
                self._feats[i] = out
        return fn

    def detection_loss(self, x, batch_idx, cls, bboxes_xywhn):
        """Detection loss through the frozen detector (ablation "Detection loss
        instead of L_ofc"). Uses Ultralytics' own criterion; check against your
        installed version, since its internals change between releases."""
        from ultralytics.cfg import get_cfg
        from ultralytics.utils import DEFAULT_CFG

        if not hasattr(self, "_criterion_ready"):
            self.model.args = get_cfg(DEFAULT_CFG)
            self._criterion_ready = True
        batch = {"img": x, "batch_idx": batch_idx, "cls": cls.view(-1, 1),
                 "bboxes": bboxes_xywhn}
        loss, _ = self.model.loss(batch)
        return loss.sum() / x.shape[0]

    def forward_all(self, x):
        """Returns the flat list of hooked features, handling the 'head' preset."""
        feats = self.forward(x)
        flat = []
        for f in feats:
            flat.extend(f if isinstance(f, (list, tuple)) else [f])
        return flat

    def train(self, mode=True):
        # keep BN statistics frozen regardless of the outer module's mode
        super().train(False)
        return self

    def forward(self, x):
        self._feats = {}
        self.model(x)
        return [self._feats[i] for i in self.indices]
