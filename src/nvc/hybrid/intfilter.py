"""The integer post-filter (docs/PLAN_hybrid.md, gate H2, amendment 1a).

Same network as `PostFilter`, computed in integers so every GPU gives the same picture (R9):
- convolution inputs are int8: the pixel planes as value - 128, ReLU outputs as 0..127, and
  the residual stream between blocks as -128..127 (one scale for the whole stream);
- weights are int8 with one scale per output channel; sums are int32;
- after each convolution: v = mulshift(sum, M, k) + C, in units of 1/256 of an output step,
  then a right shift by 8 (rounding is folded into C), then a clamp. The per-level scale and
  shift is folded into M and C, so a layer with a level has one (M, k, C) per level and channel;
- the tail gives a correction in 1/256 pixel; the output pixel is
  clamp(((pixel << 8) + correction + 128) >> 8, 0, 255).

`mulshift(a, m, k)` = floor(a * m / 2^k), computed with 32-bit operations only (WebGPU has no
64-bit integers): `a` is split into 16-bit halves. |m| < 2^14 and k in 0..31. Every 32-bit step
wraps like WebGPU's i32.

This module holds `QATFilter` (the float model with fake quantisation, for fine-tuning),
`export_int` (the integer tables), and two implementations of the exact integer network that
must agree bit for bit: `int_forward_numpy` (the plain reference) and `int_forward_torch`
(batched; convolutions in float64, which is exact for these ranges, so it can run on the GPU).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nvc.hybrid.filter import LEVELS, PostFilter

FRAC = 8                      # fractional bits of v (1/256 of an output step)
M_BITS = 14                   # |M| < 2^14
ACT_MAX = 127                 # ReLU outputs 0..127; residual stream -128..127
CENTER = 128.0 / 255.0        # inputs are (pixel - 128) / 255


# --------------------------------------------------------------------------------------------
# fake quantisation
# --------------------------------------------------------------------------------------------


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def fq_weight(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric int8 weights (fake)."""
    scale = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8) / 127.0
    return round_ste(w / scale).clamp(-127, 127) * scale


def fq_act(x: torch.Tensor, scale: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return round_ste(x / scale).clamp(lo, hi) * scale


class QATFilter(nn.Module):
    """A `PostFilter` run the integer way, with fake quantisation. The head sees the centred
    planes (pixel - 128) / 255; at construction its bias absorbs the centring, so the starting
    model matches the float one away from the frame border. The activation scales (`s_h` for
    the residual stream, `s_r[b]` for each block's middle ReLU) are fixed by `calibrate`."""

    def __init__(self, base: PostFilter, centre_head: bool = True) -> None:
        super().__init__()
        self.base = base
        if centre_head:
            with torch.no_grad():
                base.head.bias += CENTER * base.head.weight.sum((1, 2, 3))
        self.register_buffer("s_h", torch.tensor(1.0))
        self.register_buffer("s_r", torch.ones(len(base.body) // 2))

    @property
    def config(self) -> dict[str, Any]:
        return self.base.config

    def _planes(self, y, u, v):
        b = self.base
        height, width = y.shape[-2:]
        ph, pw = (-height) % b.s, (-width) % b.s
        if ph or pw:
            y = F.pad(y, (0, pw, 0, ph), mode="replicate")
            u = F.pad(u, (0, pw // 2, 0, ph // 2), mode="replicate")
            v = F.pad(v, (0, pw // 2, 0, ph // 2), mode="replicate")
        x = torch.cat([F.pixel_unshuffle(y, b.s), F.pixel_unshuffle(u, b.cs),
                       F.pixel_unshuffle(v, b.cs)], 1)
        return x - CENTER, height, width

    def _unplanes(self, out, height, width):
        b = self.base
        ny, nc = b.s * b.s, b.cs * b.cs
        y2 = F.pixel_shuffle(out[:, :ny], b.s)
        u2 = F.pixel_shuffle(out[:, ny:ny + nc], b.cs)
        v2 = F.pixel_shuffle(out[:, ny + nc:], b.cs)
        return (y2[..., :height, :width], u2[..., :height // 2, :width // 2],
                v2[..., :height // 2, :width // 2])

    def _film(self, level, n):
        b = self.base
        c = b.config["channels"]
        return b.film(level).view(n, b.film_layers, 2, c, 1, 1)

    @torch.no_grad()
    def stats(self, y, u, v, level) -> dict[str, list[torch.Tensor]]:
        """Float activations (no quantisation), for calibration."""
        b = self.base
        xc, _, _ = self._planes(y, u, v)
        film = self._film(level, xc.shape[0])
        h = F.relu(b._modulate(b.head(xc), film, 0))
        out = {"h": [h], "r": []}
        for i in range(0, len(b.body), 2):
            r = F.relu(b._modulate(b.body[i](F.relu(h)), film, 1 + i // 2))
            out["r"].append(r)
            h = h + b.body[i + 1](r)
            out["h"].append(h)
        return out

    def forward(self, y, u, v, level):
        b = self.base
        xc, height, width = self._planes(y, u, v)
        film = self._film(level, xc.shape[0])
        z = F.conv2d(xc, fq_weight(b.head.weight), b.head.bias, padding=1)
        h = fq_act(F.relu(b._modulate(z, film, 0)), self.s_h, 0, ACT_MAX)
        for i in range(0, len(b.body), 2):
            conv1, conv2 = b.body[i], b.body[i + 1]
            z = F.conv2d(F.relu(h), fq_weight(conv1.weight), conv1.bias, padding=1)
            r = fq_act(F.relu(b._modulate(z, film, 1 + i // 2)), self.s_r[i // 2], 0, ACT_MAX)
            d = F.conv2d(r, fq_weight(conv2.weight), conv2.bias, padding=1)
            h = h + round_ste(d / self.s_h) * self.s_h
            h = torch.maximum(torch.minimum(h, ACT_MAX * self.s_h), -128 * self.s_h)
        t = F.conv2d(F.relu(h), fq_weight(b.tail.weight), b.tail.bias, padding=1)
        step = 255.0 * (1 << FRAC)
        corr = round_ste(t * step) / step
        return self._unplanes(xc + CENTER + corr, height, width)


@torch.no_grad()
def calibrate(qat: QATFilter, batches, quantile: float = 0.9999,
              sample: int = 2_000_000) -> dict[str, Any]:
    """Fix the activation scales from the float model: scale = quantile(|activation|) / 127,
    pooled over `batches` of (y, u, v, level). Large pools are subsampled (fixed seed)."""
    gen = torch.Generator().manual_seed(0)
    hs: list[torch.Tensor] = []
    rs: list[list[torch.Tensor]] = [[] for _ in range(len(qat.s_r))]

    def take(t):
        t = t.abs().flatten().float().cpu()
        if t.numel() > sample:
            t = t[torch.randperm(t.numel(), generator=gen)[:sample]]
        return t

    for y, u, v, level in batches:
        st = qat.stats(y, u, v, level)
        hs.append(take(torch.cat([t.flatten() for t in st["h"]])))
        for i, t in enumerate(st["r"]):
            rs[i].append(take(t))

    def q(parts):
        t = torch.cat(parts)
        if t.numel() > 8_000_000:
            t = t[torch.randperm(t.numel(), generator=gen)[:8_000_000]]
        return float(torch.quantile(t, quantile))

    qat.s_h.fill_(q(hs) / ACT_MAX)
    for i, parts in enumerate(rs):
        qat.s_r[i] = q(parts) / ACT_MAX
    return {"s_h": float(qat.s_h), "s_r": [float(s) for s in qat.s_r], "quantile": quantile}


# --------------------------------------------------------------------------------------------
# export to integer tables
# --------------------------------------------------------------------------------------------


def _mk(real: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real multipliers -> (M, k) int32 with M / 2^k ~ real, |M| < 2^14, k in 0..31."""
    real = np.asarray(real, dtype=np.float64)
    mag = np.abs(real)
    k = np.full(real.shape, 31, dtype=np.int64)
    nz = mag > 0
    k[nz] = np.floor(np.log2((2.0 ** M_BITS - 1) / mag[nz])).astype(np.int64)
    k = np.clip(k, 0, 31)
    m = np.round(real * np.exp2(k)).astype(np.int64)
    while (over := np.abs(m) >= 2 ** M_BITS).any():
        if (k[over] == 0).any():
            raise ValueError("multiplier too large for the integer format")
        k[over] -= 1
        m = np.round(real * np.exp2(k)).astype(np.int64)
    return m.astype(np.int32), k.astype(np.int32)


@torch.no_grad()
def export_int(qat: QATFilter) -> dict[str, Any]:
    """Integer tables of a calibrated `QATFilter`. Each layer: w int8 [O, I, 3, 3]; M, k, C
    int32, [LEVELS, O] for a layer with a level, else [O]."""
    b = qat.base
    c = b.config["channels"]
    film = b.film.weight.detach().double().cpu().numpy().reshape(LEVELS, b.film_layers, 2, c)
    s_h = float(qat.s_h)
    s_r = [float(s) for s in qat.s_r]
    one = 1 << FRAC

    def layer(conv, s_in, s_out, film_layer=None, add_half=True):
        w = conv.weight.detach().double().cpu().numpy()
        sw = np.maximum(np.abs(w).max(axis=(1, 2, 3)), 1e-8) / 127.0
        wi = np.clip(np.round(w / sw[:, None, None, None]), -127, 127).astype(np.int8)
        bias = conv.bias.detach().double().cpu().numpy()
        if film_layer is None:
            g, sh = np.ones((1, len(sw))), np.zeros((1, len(sw)))
        else:
            g, sh = 1.0 + film[:, film_layer, 0], film[:, film_layer, 1]
        m, k = _mk(s_in * sw[None, :] * g / s_out * one)
        const = (bias[None, :] * g + sh) / s_out * one + (one / 2 if add_half else 0)
        cc = np.round(const).astype(np.int32)
        if film_layer is None:
            m, k, cc = m[0], k[0], cc[0]
        return {"w": wi, "M": m, "k": k, "C": cc}

    layers = {"head": layer(b.head, 1.0 / 255.0, s_h, film_layer=0)}
    for i in range(0, len(b.body), 2):
        blk = i // 2
        layers[f"body{i}"] = layer(b.body[i], s_h, s_r[blk], film_layer=1 + blk)
        layers[f"body{i + 1}"] = layer(b.body[i + 1], s_r[blk], s_h)
    layers["tail"] = layer(b.tail, s_h, 1.0 / 255.0, add_half=False)
    return {"config": dict(b.config), "frac": FRAC, "blocks": len(b.body) // 2, "layers": layers,
            "scales": {"s_h": s_h, "s_r": s_r}}


# --------------------------------------------------------------------------------------------
# exact integer inference
# --------------------------------------------------------------------------------------------


def wrap32_np(x: np.ndarray) -> np.ndarray:
    return ((x + (1 << 31)) % (1 << 32)) - (1 << 31)


def wrap32_t(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + (1 << 31), 1 << 32) - (1 << 31)


def mulshift_np(a: np.ndarray, m: np.ndarray, k: np.ndarray) -> np.ndarray:
    """floor(a * m / 2^k) with i32 steps. int64 arrays holding int32 values."""
    hi = wrap32_np((a >> 16) * m)
    lo = wrap32_np((a & 0xFFFF) * m)
    big = wrap32_np(hi + (lo >> 16)) >> np.maximum(k - 16, 0)
    small = wrap32_np(wrap32_np(hi << np.maximum(16 - k, 0)) + (lo >> np.minimum(k, 15)))
    return np.where(k >= 16, big, small)


def mulshift_t(a: torch.Tensor, m: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    hi = wrap32_t((a >> 16) * m)
    lo = wrap32_t((a & 0xFFFF) * m)
    big = wrap32_t(hi + (lo >> 16)) >> (k - 16).clamp(min=0)
    small = wrap32_t(wrap32_t(hi << (16 - k).clamp(min=0)) + (lo >> k.clamp(max=15)))
    return torch.where(k >= 16, big, small)


def _unshuffle_np(p: np.ndarray, s: int) -> np.ndarray:
    h, w = p.shape
    return p.reshape(h // s, s, w // s, s).transpose(1, 3, 0, 2).reshape(s * s, h // s, w // s)


def _shuffle_np(x: np.ndarray, s: int) -> np.ndarray:
    _, h, w = x.shape
    return x.reshape(s, s, h, w).transpose(2, 0, 3, 1).reshape(h * s, w * s)


def _conv_np(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact 3x3 convolution with zero padding: x [I, H, W] int64, w [O, I, 3, 3]."""
    i, h, wd = x.shape
    xp = np.zeros((i, h + 2, wd + 2), dtype=np.int64)
    xp[:, 1:-1, 1:-1] = x
    out = np.zeros((w.shape[0], h * wd), dtype=np.int64)
    wl = w.astype(np.int64)
    for dy in range(3):
        for dx in range(3):
            out += wl[:, :, dy, dx] @ xp[:, dy:dy + h, dx:dx + wd].reshape(i, -1)
    return out.reshape(-1, h, wd)


def _requant_np(acc, layer, level, lo=None, hi=None, shift=True):
    m, k, c = (np.asarray(layer[key], dtype=np.int64) for key in ("M", "k", "C"))
    if m.ndim == 2:
        m, k, c = m[level], k[level], c[level]
    v = wrap32_np(mulshift_np(acc, m[:, None, None], k[:, None, None]) + c[:, None, None])
    if shift:
        v = v >> FRAC
    return v if lo is None else np.clip(v, lo, hi)


def int_forward_numpy(tables: dict[str, Any], y: np.ndarray, u: np.ndarray, v: np.ndarray,
                      level: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The reference: uint8 planes y [H, W], u and v [H/2, W/2] -> filtered uint8 planes."""
    cfg = tables["config"]
    s, cs = cfg["unshuffle"], cfg["unshuffle"] // 2
    height, width = y.shape
    ph, pw = (-height) % s, (-width) % s
    yp = np.pad(y, ((0, ph), (0, pw)), mode="edge")
    up = np.pad(u, ((0, ph // 2), (0, pw // 2)), mode="edge")
    vp = np.pad(v, ((0, ph // 2), (0, pw // 2)), mode="edge")
    planes = np.concatenate([_unshuffle_np(yp, s), _unshuffle_np(up, cs),
                             _unshuffle_np(vp, cs)]).astype(np.int64)
    L = tables["layers"]
    h = _requant_np(_conv_np(planes - 128, L["head"]["w"]), L["head"], level, 0, ACT_MAX)
    for i in range(0, 2 * tables["blocks"], 2):
        r = _requant_np(_conv_np(np.maximum(h, 0), L[f"body{i}"]["w"]), L[f"body{i}"], level,
                        0, ACT_MAX)
        d = _requant_np(_conv_np(r, L[f"body{i + 1}"]["w"]), L[f"body{i + 1}"], level)
        h = np.clip(h + d, -128, ACT_MAX)
    corr = _requant_np(_conv_np(np.maximum(h, 0), L["tail"]["w"]), L["tail"], level, shift=False)
    out = np.clip(((planes << FRAC) + corr + (1 << (FRAC - 1))) >> FRAC, 0, 255).astype(np.uint8)
    ny, nc = s * s, cs * cs
    return (_shuffle_np(out[:ny], s)[:height, :width],
            _shuffle_np(out[ny:ny + nc], cs)[:height // 2, :width // 2],
            _shuffle_np(out[ny + nc:], cs)[:height // 2, :width // 2])


def tables_to_torch(tables: dict[str, Any], device) -> dict[str, Any]:
    out = {k: v for k, v in tables.items() if k != "layers"}
    out["layers"] = {
        name: {"w": torch.from_numpy(np.asarray(layer["w"], dtype=np.float64)).to(device),
               **{key: torch.from_numpy(np.asarray(layer[key], dtype=np.int64)).to(device)
                  for key in ("M", "k", "C")}}
        for name, layer in tables["layers"].items()}
    return out


def _conv_t(x: torch.Tensor, w: torch.Tensor, fp32: bool = False) -> torch.Tensor:
    """Exact integer convolution. float64: all sums are far below 2^53. fp32 (much faster on a
    GPU): every product and partial sum is an integer below 2^24 (at most 432 * 128 * 127), so
    plain fp32 multiply-adds are exact in any order; cuDNN (which may use Winograd or FFT) and
    TF32 are switched off so only such multiply-adds are used."""
    if not fp32:
        return torch.round(F.conv2d(x.double(), w, padding=1)).long()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
            out = F.conv2d(x.float(), w.float(), padding=1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return torch.round(out).long()


def _requant_t(acc, layer, level, lo=None, hi=None, shift=True):
    m, k, c = layer["M"], layer["k"], layer["C"]
    if m.dim() == 2:
        m, k, c = (t[level][:, :, None, None] for t in (m, k, c))
    else:
        m, k, c = (t[None, :, None, None] for t in (m, k, c))
    v = wrap32_t(mulshift_t(acc, m, k) + c)
    if shift:
        v = v >> FRAC
    return v if lo is None else v.clamp(lo, hi)


@torch.no_grad()
def int_forward_torch(tt: dict[str, Any], y: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                      level: torch.Tensor, fp32: bool = False
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact integer network: uint8 y [N, 1, H, W], u and v [N, 1, H/2, W/2], level
    long [N] -> uint8 planes. Same numbers as `int_forward_numpy` (`fp32`: see `_conv_t`)."""
    cfg = tt["config"]
    s, cs = cfg["unshuffle"], cfg["unshuffle"] // 2
    height, width = y.shape[-2:]
    ph, pw = (-height) % s, (-width) % s
    y, u, v = y.double(), u.double(), v.double()
    if ph or pw:
        y = F.pad(y, (0, pw, 0, ph), mode="replicate")
        u = F.pad(u, (0, pw // 2, 0, ph // 2), mode="replicate")
        v = F.pad(v, (0, pw // 2, 0, ph // 2), mode="replicate")
    planes = torch.cat([F.pixel_unshuffle(y, s), F.pixel_unshuffle(u, cs),
                        F.pixel_unshuffle(v, cs)], 1).long()
    L = tt["layers"]
    h = _requant_t(_conv_t(planes - 128, L["head"]["w"], fp32), L["head"], level, 0, ACT_MAX)
    for i in range(0, 2 * tt["blocks"], 2):
        r = _requant_t(_conv_t(h.clamp(min=0), L[f"body{i}"]["w"], fp32), L[f"body{i}"], level, 0,
                       ACT_MAX)
        d = _requant_t(_conv_t(r, L[f"body{i + 1}"]["w"], fp32), L[f"body{i + 1}"], level)
        h = (h + d).clamp(-128, ACT_MAX)
    corr = _requant_t(_conv_t(h.clamp(min=0), L["tail"]["w"], fp32), L["tail"], level, shift=False)
    out = (((planes << FRAC) + corr + (1 << (FRAC - 1))) >> FRAC).clamp(0, 255).to(torch.uint8)
    ny, nc = s * s, cs * cs
    return (F.pixel_shuffle(out[:, :ny], s)[..., :height, :width],
            F.pixel_shuffle(out[:, ny:ny + nc], cs)[..., :height // 2, :width // 2],
            F.pixel_shuffle(out[:, ny + nc:], cs)[..., :height // 2, :width // 2])
