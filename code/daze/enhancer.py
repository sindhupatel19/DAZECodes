"""Zero-DCE++-style curve-estimation enhancer (paper Sec. 3.2, Eq. 3)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, 1, 1, groups=cin)
        self.pw = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class CurveEnhancer(nn.Module):
    """7 depthwise-separable conv layers with symmetric skip concatenations.

    channels: C, iters: N curve applications, scale: s down-sampling factor
    for curve-map estimation.
    """

    def __init__(self, channels=32, iters=8, scale=4):
        super().__init__()
        c = channels
        self.iters, self.scale = iters, scale
        self.e1 = DSConv(3, c)
        self.e2 = DSConv(c, c)
        self.e3 = DSConv(c, c)
        self.e4 = DSConv(c, c)
        self.e5 = DSConv(2 * c, c)
        self.e6 = DSConv(2 * c, c)
        self.e7 = DSConv(2 * c, 3)
        self.act = nn.ReLU(inplace=True)

    def curve_map(self, x):
        xs = x if self.scale == 1 else F.interpolate(
            x, scale_factor=1 / self.scale, mode="bilinear", align_corners=False)
        x1 = self.act(self.e1(xs))
        x2 = self.act(self.e2(x1))
        x3 = self.act(self.e3(x2))
        x4 = self.act(self.e4(x3))
        x5 = self.act(self.e5(torch.cat([x3, x4], 1)))
        x6 = self.act(self.e6(torch.cat([x2, x5], 1)))
        A = torch.tanh(self.e7(torch.cat([x1, x6], 1)))
        if self.scale != 1:
            A = F.interpolate(A, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return A

    def forward(self, x):
        A = self.curve_map(x)
        y = x
        for _ in range(self.iters):
            y = y + A * y * (1 - y)
        return y.clamp(0, 1), A


class GatedEnhancer(nn.Module):
    """Deployment wrapper: bypass enhancement for well-exposed frames (Sec. 3.3)."""

    def __init__(self, enhancer, tau=0.35):
        super().__init__()
        self.enhancer, self.tau = enhancer, tau

    def forward(self, x):
        luma = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean((1, 2))
        y, _ = self.enhancer(x)
        keep = (luma >= self.tau).view(-1, 1, 1, 1).to(x.dtype)
        return keep * x + (1 - keep) * y


def count_params(m):
    return sum(p.numel() for p in m.parameters())
