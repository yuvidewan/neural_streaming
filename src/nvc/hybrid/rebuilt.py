"""Our rebuild of the post-processor of Hu et al., "Standard compliant video coding using low
complexity, switchable neural wrappers" (ICIP 2024, arXiv 2407.07395), for the final test's baseline
B2 (docs/PLAN_hybrid.md, amendment 1c part 2). No code or weights were published.

From the paper (Fig. 3 and section 3.2): a U-Net on the half-size grid; every kernel larger than 1x1
works per channel, 1x1 layers mix channels; the four luma channels of the output are added to the input
luma, chroma passes a learned 3x3 layer first; one set of weights per coded size; a frame coded at a
smaller size is enlarged bilinearly before the network. 8,188 parameters here, 8.2 K in the paper.
506 multiply-adds per pixel here and 516 in the paper by the paper's counting tool (thop), which counts an
enlarging layer at its output size; 403 when it is counted at its input size, as our own filters are. Not stated there and chosen by us: ReLU after each 1x1 layer but the
last, and the start at "no change".
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

MULTIPLE = 16              # luma sides the U-Net needs: 2x unshuffle, then three halvings


def _mix(a: int, b: int) -> nn.Conv2d:
    return nn.Conv2d(a, b, 1)


def _each(n: int, kernel: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(n, n, kernel, stride, kernel // 2, groups=n)


def _up(n: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(n, n, 5, 2, 2, 1, groups=n)


class RebuiltPostProcessor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head, self.d0 = _mix(6, 16), _each(16, 3)
        self.down1, self.m1 = _each(16, 5, 2), _mix(16, 16)
        self.down2, self.m2 = _each(16, 5, 2), _mix(16, 32)
        self.down3, self.d3, self.m3 = _each(32, 5, 2), _each(32, 3), _mix(32, 32)
        self.up2, self.n2 = _up(32), _mix(64, 16)
        self.up1, self.n1 = _up(16), _mix(32, 16)
        self.up0, self.n0, self.d1, self.tail = _up(16), _mix(32, 16), _each(16, 3), _mix(16, 6)
        self.chroma = nn.Conv2d(2, 2, 3, 1, 1)
        nn.init.normal_(self.tail.weight, std=0.001)
        nn.init.zeros_(self.tail.bias)
        nn.init.dirac_(self.chroma.weight)
        nn.init.zeros_(self.chroma.bias)

    def forward(self, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Decoded (or bilinearly enlarged) planes in [0, 1], [N, 1, H, W] and half-size chroma."""
        h, w = y.shape[-2:]
        ph, pw = -h % MULTIPLE, -w % MULTIPLE
        uv = torch.cat([u, v], 1)
        yp, uvp = y, uv
        if ph or pw:
            yp = F.pad(y, (0, pw, 0, ph), mode="replicate")
            uvp = F.pad(uv, (0, pw // 2, 0, ph // 2), mode="replicate")
        x0 = self.d0(F.relu(self.head(torch.cat([F.pixel_unshuffle(yp, 2), uvp], 1))))
        x1 = F.relu(self.m1(self.down1(x0)))
        x2 = F.relu(self.m2(self.down2(x1)))
        x = F.relu(self.m3(self.d3(self.down3(x2))))
        x = F.relu(self.n2(torch.cat([self.up2(x), x2], 1)))
        x = F.relu(self.n1(torch.cat([self.up1(x), x1], 1)))
        x = self.tail(self.d1(F.relu(self.n0(torch.cat([self.up0(x), x0], 1)))))
        luma = y + F.pixel_shuffle(x[:, :4], 2)[..., :h, :w]
        chroma = (self.chroma(uvp) + x[:, 4:])[..., :h // 2, :w // 2]
        return luma, chroma[:, :1], chroma[:, 1:]
