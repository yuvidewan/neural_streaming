"""A faster exact integer filter for the sender (docs/PLAN_hybrid.md, gate H6).

`intfilter.int_forward_torch` reproduces the player's 32-bit arithmetic step by step: after each
convolution, `mulshift` splits the sum into 16-bit halves and wraps every partial result to 32
bits (about 20 elementwise int64 operations per layer). With |sum| < 2^24 and |M| < 2^14 (true
for every exported layer: at most 9 x 48 x 128 x 127 and the export's 14-bit multipliers), that
is exactly wrap32(floor(sum * M / 2^k) + C):
- the halves (sum >> 16) * M and (sum & 0xFFFF) * M never wrap (below 2^22 and 2^30);
- for k >= 16, mulshift = floor((hi + (lo >> 16)) / 2^(k - 16)) = floor(sum * M / 2^k), which
  is below 2^23 in size;
- for k < 16, mulshift = wrap32(hi * 2^(16 - k) + floor(lo / 2^k)) = wrap32(floor(sum * M / 2^k)),
  since wrapping commutes with addition (all modulo 2^32);
- and the requant's wrap32(mulshift + C) = wrap32(floor(sum * M / 2^k) + C) for the same reason.
So each layer is one int64 multiply, a shift, an add and (only where a wrap is possible) a
bitwise wrap. A layer whose sum can never leave the 32-bit range skips the wrap; the check uses
the largest possible sum and the layer's M, k and C. A layer outside the two preconditions keeps
intfilter's emulation. Output is identical to `intfilter.int_forward_numpy`
(tests/test_hybrid_fastint.py).

In full v2 and light v2, the first convolution of the first and second blocks has multipliers
up to 2^13 (k down to 1, a channel with a tiny output scale): a worst-case input would wrap in
the player and in the reference alike (so they still agree), while real frames stay in range
(4,992 of 4,992 development frames bit-exact on both GPUs, 2026-12-17).

The sender needs this speed: per 1080p frame it runs the filter at three candidate levels
(the sender rule) within a frame time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nvc.hybrid import intfilter as qi
from nvc.hybrid.intfilter import ACT_MAX, FRAC

LIMIT = (1 << 31) - (1 << 17)        # margin below the 32-bit range


def layer_inputs(name: str, tables: dict[str, Any]) -> int:
    return int(np.asarray(tables["layers"][name]["w"]).shape[1])


def max_sum(in_ch: int) -> int:
    """Largest |sum| of a 3x3 convolution of int8 inputs (|x| <= 128) and int8 weights (<= 127)."""
    return 9 * in_ch * 128 * 127


def preconditions(layer: dict[str, Any], in_ch: int) -> bool:
    """|sum| < 2^24 and |M| < 2^14: the short form equals the player's arithmetic."""
    return max_sum(in_ch) < 1 << 24 and bool(np.all(np.abs(np.asarray(layer["M"], dtype=np.int64)) < 1 << 14))


def never_wraps(layer: dict[str, Any], in_ch: int) -> bool:
    """True if floor(sum * M / 2^k) + C stays inside the 32-bit range for every possible sum,
    so the wrap can be skipped."""
    a = max_sum(in_ch)
    m = np.abs(np.asarray(layer["M"], dtype=np.float64))
    k = np.asarray(layer["k"], dtype=np.float64)
    c = np.abs(np.asarray(layer["C"], dtype=np.float64))
    return bool(np.all(a * m / np.exp2(k) + 1.0 + c < LIMIT))


class FastInt:
    """Exported integer tables on a device, for `forward`."""

    def __init__(self, tables: dict[str, Any], device) -> None:
        cfg = tables["config"]
        if cfg.get("temporal") or cfg.get("up"):
            raise ValueError("the sender's fast path covers the spatial filters only")
        self.tables, self.device = tables, torch.device(device)
        self.tt = qi.tables_to_torch(tables, self.device)
        self.cfg, self.blocks = cfg, tables["blocks"]
        self.short = {name: preconditions(layer, layer_inputs(name, tables))
                      for name, layer in tables["layers"].items()}
        self.wrap = {name: not never_wraps(layer, layer_inputs(name, tables))
                     for name, layer in tables["layers"].items()}
        self.int8 = self.device.type == "cuda"
        self.w8 = {name: torch.from_numpy(np.asarray(layer["w"], dtype=np.int8)).to(self.device)
                   for name, layer in tables["layers"].items()}

    def _conv(self, x: torch.Tensor, name: str, pad: int = 0) -> torch.Tensor:
        if self.int8:
            return qi._conv_i8(x, self.w8[name], pad)
        return qi._conv_t(x, self.tt["layers"][name]["w"], False, pad)

    def _requant(self, acc, name, level, lo=None, hi=None, shift=True):
        layer = self.tt["layers"][name]
        if not self.short[name]:
            return qi._requant_t(acc, layer, level, lo, hi, shift)
        m, k, c = layer["M"], layer["k"], layer["C"]
        if m.dim() == 2:
            m, k, c = (t[level][:, :, None, None] for t in (m, k, c))
        else:
            m, k, c = (t[None, :, None, None] for t in (m, k, c))
        v = ((acc.long() * m) >> k) + c
        if self.wrap[name]:
            v = ((v + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
        if shift:
            v = v >> FRAC
        return v if lo is None else v.clamp(lo, hi)

    @torch.no_grad()
    def forward(self, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor, level: torch.Tensor):
        """uint8 y [N, 1, H, W], u and v [N, 1, H/2, W/2], level long [N] -> uint8 planes."""
        cfg = self.cfg
        s, cs = cfg["unshuffle"], cfg["unshuffle"] // 2
        height, width = y.shape[-2:]
        planes = qi._filter_planes_t(cfg, y, u, v)
        h = self._requant(self._conv(planes - 128, "head", pad=-128), "head", level, 0, ACT_MAX)
        for i in range(0, 2 * self.blocks, 2):
            r = self._requant(self._conv(h, f"body{i}"), f"body{i}", level, 0, ACT_MAX)
            d = self._requant(self._conv(r, f"body{i + 1}"), f"body{i + 1}", level)
            h = (h + d).clamp(-128, ACT_MAX)
        corr = self._requant(self._conv(h.clamp(min=0), "tail"), "tail", level, shift=False)
        out = (((planes << FRAC) + corr + (1 << (FRAC - 1))) >> FRAC).clamp(0, 255).to(torch.uint8)
        ny, nc = s * s, cs * cs
        return (F.pixel_shuffle(out[:, :ny], s)[..., :height, :width],
                F.pixel_shuffle(out[:, ny:ny + nc], cs)[..., :height // 2, :width // 2],
                F.pixel_shuffle(out[:, ny + nc:], cs)[..., :height // 2, :width // 2])
