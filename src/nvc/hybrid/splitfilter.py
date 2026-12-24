"""The exact integer filter in two parts, for scoring many choices per frame
(docs/PLAN_more_savings.md): the body once per level, then the last layer as often as wanted
(with and without a correction).

Same numbers as `intfilter.int_forward_numpy` (tests/test_hybrid_correction.py), about three
times faster than `fastint.FastInt` on CUDA:
- convolutions in 32-bit floats with cuDNN off: every partial sum is a whole number below 2^24
  (`intfilter._conv_t`), so plain multiply-adds are exact in any order. (With cuDNN on they were
  not: it may pick a Winograd transform, and sums were then off by up to 0.5.)
- the requant floor(floor(sum * M / 2^k) + C) / 2^8) is one multiply-add and one floor in 64-bit
  floats: sum * M / 2^k + C is exact there (37 bits and a few), and nested floors of whole-number
  shifts and divisions equal one floor. Layers that could wrap 32 bits keep the wrap.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nvc.hybrid import intfilter as qi
from nvc.hybrid.fastint import layer_inputs, never_wraps, preconditions
from nvc.hybrid.intfilter import ACT_MAX, FRAC


class SplitFilter:
    def __init__(self, tables: dict[str, Any], device) -> None:
        cfg = tables["config"]
        if cfg.get("temporal") or cfg.get("up"):
            raise ValueError("spatial filters only")
        for name, layer in tables["layers"].items():
            if not preconditions(layer, layer_inputs(name, tables)):
                raise ValueError(f"layer {name} needs the reference arithmetic")
        self.tables, self.cfg, self.blocks = tables, cfg, tables["blocks"]
        self.device = torch.device(device)
        self.layers = {name: self.prepare(layer, layer_inputs(name, tables))
                       for name, layer in tables["layers"].items()}

    def prepare(self, layer: dict[str, Any], inputs: int) -> dict[str, Any]:
        """A layer's tables on the device; also used for a corrected last layer."""
        def on(x, dtype):
            return torch.from_numpy(np.asarray(x, dtype=np.float64)).to(self.device, dtype)
        ratio = np.asarray(layer["M"], dtype=np.float64) / np.exp2(np.asarray(layer["k"], dtype=np.float64))
        return {"w": on(layer["w"], torch.float32), "ratio": on(ratio, torch.float64),
                "C": on(layer["C"], torch.float64), "wrap": not never_wraps(layer, inputs)}

    def _sum(self, x: torch.Tensor, layer: dict[str, Any], pad: int = 0) -> torch.Tensor:
        tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
                return F.conv2d(F.pad(x, (1, 1, 1, 1), value=pad), layer["w"]).double()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    @staticmethod
    def _requant(acc: torch.Tensor, layer: dict[str, Any], level: torch.Tensor | None) -> torch.Tensor:
        """floor((wrap32(floor(sum M / 2^k) + C)) / 2^8), in 64-bit floats."""
        r, c = layer["ratio"], layer["C"]
        r, c = (t[level][:, :, None, None] if t.dim() == 2 else t[None, :, None, None] for t in (r, c))
        if layer["wrap"]:
            v = torch.floor(acc * r) + c
            v = torch.remainder(v + 2.0 ** 31, 2.0 ** 32) - 2.0 ** 31
            return torch.floor(v / (1 << FRAC))
        return torch.addcmul(c / (1 << FRAC), acc, r / (1 << FRAC)).floor_()

    @torch.no_grad()
    def body(self, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor, levels: list[int]):
        """uint8 planes [1, 1, ., .] -> (features [levels, I, h, w] as whole numbers 0..127,
        the 24 input planes [1, 24, h, w])."""
        planes = qi._filter_planes_t(self.cfg, y, u, v).float()
        level = torch.tensor(levels, device=self.device)
        L = self.layers
        acc = self._sum(planes - 128, L["head"], pad=-128)
        h = self._requant(acc, L["head"], level).clamp_(0, ACT_MAX).float()
        for i in range(0, 2 * self.blocks, 2):
            r = self._requant(self._sum(h, L[f"body{i}"]), L[f"body{i}"], level).clamp_(0, ACT_MAX).float()
            d = self._requant(self._sum(r, L[f"body{i + 1}"]), L[f"body{i + 1}"], level)
            h = (d + h).clamp_(-128, ACT_MAX).float()
        return h.clamp_(min=0), planes

    @torch.no_grad()
    def tail(self, features: torch.Tensor, planes: torch.Tensor, layer: dict[str, Any] | None = None):
        """(the filtered 24 planes 0..255 as whole numbers, the same before rounding)."""
        layer = layer or self.layers["tail"]
        acc = self._sum(features, layer)
        r, c = (layer[k][None, :, None, None] for k in ("ratio", "C"))
        v = torch.floor(acc * r) + c
        if layer["wrap"]:
            v = torch.remainder(v + 2.0 ** 31, 2.0 ** 32) - 2.0 ** 31
        exact = v / (1 << FRAC) + planes
        return torch.floor(exact + 0.5).clamp_(0, 255), exact

    def shuffled(self, out: torch.Tensor, height: int, width: int):
        """24 planes -> (y, u, v), cropped to the picture."""
        s, cs = self.cfg["unshuffle"], self.cfg["unshuffle"] // 2
        ny, nc = s * s, cs * cs
        return (F.pixel_shuffle(out[:, :ny], s)[..., :height, :width],
                F.pixel_shuffle(out[:, ny:ny + nc], cs)[..., :height // 2, :width // 2],
                F.pixel_shuffle(out[:, ny + nc:], cs)[..., :height // 2, :width // 2])
