"""The integer post-filter (docs/PLAN_hybrid.md, gate H2, amendment 1a).

Same network as `PostFilter`, computed in integers so every GPU gives the same picture (R9):
- convolution inputs are int8: the pixel planes as value - 128 (padded with -128 at the frame
  border, i.e. black, exactly like the float filter's zero padding), the residual stream h as
  -128..127 (each block's first convolution reads h itself, as in `PostFilter`), and ReLU
  outputs as 0..127 (a block's middle, and relu(h) for the tail). Every activation channel has
  its own scale: a layer's input scales are folded into its int8 weights and its output scales
  into its (M, k, C), so per-channel scales cost nothing at run time;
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

from nvc.hybrid.filter import LEVELS, PostFilter, UpFilter, bilinear2x_int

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


def fq_weight_in(w: torch.Tensor, s_in: torch.Tensor | None) -> torch.Tensor:
    """int8 weights of a layer whose input channel c has scale s_in[c]: the integer weights
    are those of w * s_in (per output channel), as `export_int` makes them."""
    if s_in is None:
        return fq_weight(w)
    s = s_in.view(1, -1, 1, 1)
    return fq_weight(w * s) / s


def fq_act(x: torch.Tensor, scale: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Fake int8 activations; `scale` is a scalar or one value per channel."""
    if scale.dim() == 1:
        scale = scale.view(1, -1, 1, 1)
    return round_ste(x / scale).clamp(lo, hi) * scale


def pad_head(xc: torch.Tensor) -> torch.Tensor:
    """The float filter zero-pads its input in [0, 1]; on the centred planes that is -CENTER
    (pixel 0), which the integer head receives as -128."""
    return F.pad(xc, (1, 1, 1, 1), value=-CENTER)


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
        self.quantize = True                       # False: the same graph with no rounding
        c = base.config["channels"]
        self.register_buffer("s_h", torch.ones(c))                       # per channel
        self.register_buffer("s_r", torch.ones(len(base.body) // 2, c))  # per block, per channel

    @property
    def config(self) -> dict[str, Any]:
        return self.base.config

    def learn_scales(self, spread: float = 8.0) -> None:
        """Make the activation scales trainable (learned step sizes), as logs so they stay
        positive, each kept within a factor `spread` of its calibrated value. The buffers
        `s_h` and `s_r` follow the learned values, so `export_int` reads them as before."""
        self.log_s_h = nn.Parameter(self.s_h.detach().log().clone())
        self.log_s_r = nn.Parameter(self.s_r.detach().log().clone())
        self.register_buffer("log_s_h0", self.log_s_h.detach().clone())
        self.register_buffer("log_s_r0", self.log_s_r.detach().clone())
        self.scale_spread = float(np.log(spread))

    @property
    def learning_scales(self) -> bool:
        return "log_s_h" in self._parameters

    def _scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.learning_scales:
            return self.s_h, self.s_r
        return self.log_s_h.exp(), self.log_s_r.exp()

    @torch.no_grad()
    def sync_scales(self) -> None:
        """Keep the learned scales within their spread and copy them into the buffers."""
        if self.learning_scales:
            d = self.scale_spread
            self.log_s_h.copy_(torch.clamp(self.log_s_h, self.log_s_h0 - d, self.log_s_h0 + d))
            self.log_s_r.copy_(torch.clamp(self.log_s_r, self.log_s_r0 - d, self.log_s_r0 + d))
            self.s_h.copy_(self.log_s_h.exp())
            self.s_r.copy_(self.log_s_r.exp())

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

    @property
    def up(self) -> bool:
        return bool(self.base.config.get("up", False))

    def _inputs(self, y, u, v, prev=None):
        """(centred head input, output base planes in [0, 1], geometry) for the three modes:
        filter, temporal (the previous frame's centred planes after the current ones) and up
        (the half-size frame in, the exact integer bilinear upscale as the base)."""
        if self.up:
            xin = UpFilter.low_planes(y, u, v) - CENTER
            return xin, UpFilter.base_planes(y, u, v), None
        xc, height, width = self._planes(y, u, v)
        if self.base.config.get("temporal"):
            pc, _, _ = self._planes(*(prev if prev is not None else (y, u, v)))
            xin = torch.cat([xc, pc], 1)
        else:
            xin = xc
        return xin, xc + CENTER, (height, width)

    def _outputs(self, out, geometry):
        return UpFilter.shuffled(out) if geometry is None else self._unplanes(out, *geometry)

    def _film(self, level, n):
        b = self.base
        c = b.config["channels"]
        return b.film(level).view(n, b.film_layers, 2, c, 1, 1)

    @torch.no_grad()
    def stats(self, y, u, v, level, prev=None) -> dict[str, list[torch.Tensor]]:
        """Float activations (no quantisation), for calibration."""
        b = self.base
        xc, _, _ = self._inputs(y, u, v, prev)
        film = self._film(level, xc.shape[0])
        h = F.relu(b._modulate(F.conv2d(pad_head(xc), b.head.weight, b.head.bias), film, 0))
        out = {"h": [h], "r": []}
        for i in range(0, len(b.body), 2):
            r = F.relu(b._modulate(b.body[i](h), film, 1 + i // 2))
            out["r"].append(r)
            h = h + b.body[i + 1](r)
            out["h"].append(h)
        return out

    @torch.no_grad()
    def stats_int(self, y, u, v, level, prev=None) -> dict[str, list[torch.Tensor]]:
        """Activations of the integer path (rounding and clamps on, the current scales), each
        taken just before its clamp, for `calibrate_int`. Once a model has trained with the
        clamps, its float path no longer says what the integer path carries: a model of phase
        2 measured 242 in the float residual stream where the integer one held under 2."""
        b = self.base
        xc, _, _ = self._inputs(y, u, v, prev)
        film = self._film(level, xc.shape[0])
        sh = self.s_h.view(1, -1, 1, 1)
        z = F.conv2d(pad_head(xc), fq_weight_in(b.head.weight, None), b.head.bias)
        h = F.relu(b._modulate(z, film, 0))
        out = {"h": [h], "r": []}
        h = fq_act(h, self.s_h, 0, ACT_MAX)
        for i in range(0, len(b.body), 2):
            conv1, conv2 = b.body[i], b.body[i + 1]
            sr = self.s_r[i // 2]
            z = F.conv2d(h, fq_weight_in(conv1.weight, self.s_h), conv1.bias, padding=1)
            r = F.relu(b._modulate(z, film, 1 + i // 2))
            out["r"].append(r)
            r = fq_act(r, sr, 0, ACT_MAX)
            d = F.conv2d(r, fq_weight_in(conv2.weight, sr), conv2.bias, padding=1)
            h = h + torch.round(d / sh) * sh
            out["h"].append(h)
            h = torch.maximum(torch.minimum(h, ACT_MAX * sh), -128 * sh)
        return out

    def forward(self, y, u, v, level, prev=None):
        b = self.base
        xc, base_planes, geometry = self._inputs(y, u, v, prev)
        film = self._film(level, xc.shape[0])
        q = self.quantize
        fw = fq_weight_in if q else (lambda w, s: w)
        s_h, s_r = self._scales()
        sh = s_h.view(1, -1, 1, 1)
        z = F.conv2d(pad_head(xc), fw(b.head.weight, None), b.head.bias)
        h = F.relu(b._modulate(z, film, 0))
        if q:
            h = fq_act(h, s_h, 0, ACT_MAX)
        for i in range(0, len(b.body), 2):
            conv1, conv2 = b.body[i], b.body[i + 1]
            sr = s_r[i // 2]
            z = F.conv2d(h, fw(conv1.weight, s_h), conv1.bias, padding=1)
            r = F.relu(b._modulate(z, film, 1 + i // 2))
            if q:
                r = fq_act(r, sr, 0, ACT_MAX)
            d = F.conv2d(r, fw(conv2.weight, sr), conv2.bias, padding=1)
            if q:
                h = h + round_ste(d / sh) * sh
                h = torch.maximum(torch.minimum(h, ACT_MAX * sh), -128 * sh)
            else:
                h = h + d
        t = F.conv2d(F.relu(h), fw(b.tail.weight, s_h), b.tail.bias, padding=1)
        if q:
            step = 255.0 * (1 << FRAC)
            t = round_ste(t * step) / step
        return self._outputs(base_planes + t, geometry)


@torch.no_grad()
def calibrate(qat: QATFilter, batches, quantile: float = 0.9999,
              per_channel: int = 200_000, floor: float = 1e-4,
              last_positive: bool = False) -> dict[str, Any]:
    """Fix the activation scales from the float model, one per channel: scale =
    quantile(|activation|) / 127 over `batches` of (y, u, v, level), the residual stream's
    channels pooled over every block. At most `per_channel` values per channel are kept (fixed
    seed); a channel that is (nearly) always zero gets the floor.

    `last_positive` measures the last stream point by its positive part, as `calibrate_int`
    does: the tail sees it through a ReLU, so its negative values never reach the output. The
    pilot (gate H2) was calibrated without it: its last point's negative tail is about 3x its
    positive part and set the shared stream scale, and its integer gain before fine-tuning was
    +0.250 dB against +0.361 dB with it (float +0.471; 2026-12-21). Off by default so that the
    shipped pilot's records rebuild."""
    gen = torch.Generator().manual_seed(0)
    c = qat.s_h.numel()
    hs: list[torch.Tensor] = []
    rs: list[list[torch.Tensor]] = [[] for _ in range(qat.s_r.shape[0])]

    def chans(t):                                   # [N, C, H, W] -> [C, k] |values|
        t = t.abs().transpose(0, 1).reshape(c, -1).float().cpu()
        if t.shape[1] > per_channel:
            t = t[:, torch.randperm(t.shape[1], generator=gen)[:per_channel]]
        return t

    for batch in batches:
        y, u, v, level = batch[:4]
        prev = tuple(batch[4:7]) if len(batch) > 4 else None
        st = qat.stats(y, u, v, level, prev)
        if last_positive:
            st["h"][-1] = st["h"][-1].clamp_min(0)
        hs.append(torch.cat([chans(t) for t in st["h"]], 1))
        for i, t in enumerate(st["r"]):
            rs[i].append(chans(t))

    def q(parts):
        t = torch.cat(parts, 1)
        if t.shape[1] > 4 * per_channel:
            t = t[:, torch.randperm(t.shape[1], generator=gen)[:4 * per_channel]]
        return (torch.quantile(t, quantile, dim=1) / ACT_MAX).clamp_min(floor)

    qat.s_h.copy_(q(hs).to(qat.s_h.device))
    for i, parts in enumerate(rs):
        qat.s_r[i] = q(parts).to(qat.s_r.device)
    return {"s_h": qat.s_h.tolist(), "s_r": qat.s_r.tolist(), "quantile": quantile,
            "last_positive": last_positive}


@torch.no_grad()
def calibrate_int(qat: QATFilter, batches, quantile: float = 0.9999, passes: int = 3,
                  per_channel: int = 200_000, rel_floor: float = 0.01) -> dict[str, Any]:
    """Activation scales measured on the integer path itself (`QATFilter.stats_int`): scale =
    quantile(|value before the clamp|) / 127, per channel, the residual stream pooled over
    every block. A scale that is too small shows up as values past the clamp and grows; one
    that is too large shrinks. Each pass starts from the scales of the one before, so a
    clamp early in the network that moves is seen by the layers after it.

    The last point of the residual stream counts by its positive part only: the tail sees it
    through a ReLU (`h.clamp(min=0)` after the clamp to -128..127 in the integer network), so its
    negative values never reach the output, and clipping them at -128 changes nothing. Measured
    by |value|, a channel of that point that had stopped firing drifted negative without limit
    (nothing pushes back through a ReLU), set its channel's one scale for the whole stream, and
    rounded the useful values of the earlier points away: the temporal run of 2026-12-19 went
    from a scale 3x too large at 0.25 h to 900x at 1.75 h, every channel of the last point dead,
    held-out gain +0.178 dB -> 0.0000 (diagnosis, 2026-12-19).

    A quiet channel, one whose scale comes out below `rel_floor` times the median scale of its
    tensor's live channels (those above `rel_floor` times its largest scale), a channel that
    never fires included, gets that median scale: if it comes back to life it has a typical
    channel's headroom. History:
    - the fixed floor of `calibrate` (1e-4) let a dead channel's requant multiplier pass 2^14 once
      the layer's weights were large, and the integer export failed (2026-12-10);
    - a floor of 1% of the median over all channels became 1e-8 when more than half of a tensor's
      channels had stopped firing, and a channel that came back was 100% clipped until the next
      calibration grew it x356,000 (2026-12-17);
    - a floor of 1% of the live median still left a quiet channel that came back to life 100%
      clipped until the next calibration; after a gap of 43,000 steps, five such channels freed
      at once moved the loss +200% and killed the upscaler (2026-12-17, user's decision: the
      median floor)."""
    gen = torch.Generator().manual_seed(0)
    c = qat.s_h.numel()

    def chans(t):                                   # [N, C, H, W] -> [C, k] |values|
        t = t.abs().transpose(0, 1).reshape(c, -1).float().cpu()
        if t.shape[1] > per_channel:
            t = t[:, torch.randperm(t.shape[1], generator=gen)[:per_channel]]
        return t

    def q(parts):
        t = torch.cat(parts, 1)
        if t.shape[1] > 4 * per_channel:
            t = t[:, torch.randperm(t.shape[1], generator=gen)[:4 * per_channel]]
        s = torch.quantile(t, quantile, dim=1) / ACT_MAX
        top = float(s.max())
        if top <= 0:
            return s.clamp_min(1e-8)
        live = s > rel_floor * top        # nearly silent channels must not pull the median down
        median = float(s[live].median())
        return torch.where(s < median * rel_floor, torch.full_like(s, median), s)

    changes = []
    clipped = []                                    # first pass: share past each clamp
    for pass_no in range(passes):
        hs: list[torch.Tensor] = []
        rs: list[list[torch.Tensor]] = [[] for _ in range(qat.s_r.shape[0])]
        for batch in batches:
            y, u, v, level = batch[:4]
            prev = tuple(batch[4:7]) if len(batch) > 4 else None
            st = qat.stats_int(y, u, v, level, prev)
            # the last stream point by its positive part (see above)
            st["h"][-1] = st["h"][-1].clamp_min(0)
            if pass_no == 0:                         # [points, channels] shares past the clamp
                sh = qat.s_h.view(1, -1, 1, 1)
                clipped.append(torch.stack(
                    [(t.abs() > ACT_MAX * sh).float().mean((0, 2, 3)) for t in st["h"]]
                    + [(t > ACT_MAX * qat.s_r[i].view(1, -1, 1, 1)).float().mean((0, 2, 3))
                       for i, t in enumerate(st["r"])]).cpu())
            hs.append(torch.cat([chans(t) for t in st["h"]], 1))
            for i, t in enumerate(st["r"]):
                rs[i].append(chans(t))
        new_h = q(hs).to(qat.s_h.device)
        new_r = torch.stack([q(parts) for parts in rs]).to(qat.s_r.device)
        old = torch.cat([qat.s_h.flatten(), qat.s_r.flatten()])
        new = torch.cat([new_h.flatten(), new_r.flatten()])
        changes.append(float((new / old).log().abs().max().exp()))
        qat.s_h.copy_(new_h)
        qat.s_r.copy_(new_r)
    # shares with the scales in force before this calibration: per point, over all its values
    # (worst point), over its typical channel (the median; the clipping bar, decided by the user
    # on 2026-12-10 after one revived channel alone put a point at 2.2%), and the worst channel
    share = torch.stack(clipped).mean(0)
    n_h = len(qat.base.body) // 2 + 1
    names = [f"h{i}" for i in range(n_h)] + [f"r{i}" for i in range(qat.s_r.shape[0])]
    worst = int(share.argmax())
    point, channel = divmod(worst, share.shape[1])
    return {"s_h": qat.s_h.tolist(), "s_r": qat.s_r.tolist(), "quantile": quantile,
            "max_change_per_pass": changes,
            "clipped_before": float(share.mean(1).max()),
            "clipped_median": float(share.median(1).values.max()),
            "clipped_worst_channel": {"share": float(share.max()), "point": names[point],
                                      "channel": channel}}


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
    qat.sync_scales()
    film = b.film.weight.detach().double().cpu().numpy().reshape(LEVELS, b.film_layers, 2, c)
    s_h = qat.s_h.detach().double().cpu().numpy()
    s_r = qat.s_r.detach().double().cpu().numpy()
    one = 1 << FRAC

    def layer(conv, s_in, s_out, film_layer=None, add_half=True):
        """s_in: scalar or [I]; s_out: scalar or [O]."""
        w = conv.weight.detach().double().cpu().numpy()
        w = w * np.broadcast_to(np.asarray(s_in, dtype=np.float64), (w.shape[1],))[None, :, None, None]
        sw = np.maximum(np.abs(w).max(axis=(1, 2, 3)), 1e-12) / 127.0
        wi = np.clip(np.round(w / sw[:, None, None, None]), -127, 127).astype(np.int8)
        bias = conv.bias.detach().double().cpu().numpy()
        so = np.broadcast_to(np.asarray(s_out, dtype=np.float64), (len(sw),))[None, :]
        if film_layer is None:
            g, sh = np.ones((1, len(sw))), np.zeros((1, len(sw)))
        else:
            g, sh = 1.0 + film[:, film_layer, 0], film[:, film_layer, 1]
        m, k = _mk(sw[None, :] * g / so * one)
        const = (bias[None, :] * g + sh) / so * one + (one / 2 if add_half else 0)
        if np.abs(const).max() >= 2.0 ** 31 - 2.0 ** 24:   # never wrap silently
            raise ValueError("requant constant too large for the integer format")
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
            "scales": {"s_h": s_h.tolist(), "s_r": s_r.tolist()}}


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


def _conv_np(x: np.ndarray, w: np.ndarray, pad: int = 0) -> np.ndarray:
    """Exact 3x3 convolution with zero padding: x [I, H, W] int64, w [O, I, 3, 3]."""
    i, h, wd = x.shape
    xp = np.full((i, h + 2, wd + 2), pad, dtype=np.int64)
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


def bilinear2x_np(p: np.ndarray) -> np.ndarray:
    """`filter.bilinear2x_int` in NumPy: (9a + 3b + 3c + d + 8) >> 4, edges replicated."""
    x = np.pad(p.astype(np.int64), 1, mode="edge")
    c, up, dn = x[1:-1, 1:-1], x[:-2, 1:-1], x[2:, 1:-1]
    lf, rt = x[1:-1, :-2], x[1:-1, 2:]
    out = np.empty((2 * p.shape[0], 2 * p.shape[1]), dtype=np.int64)
    out[0::2, 0::2] = 9 * c + 3 * up + 3 * lf + x[:-2, :-2]
    out[0::2, 1::2] = 9 * c + 3 * up + 3 * rt + x[:-2, 2:]
    out[1::2, 0::2] = 9 * c + 3 * dn + 3 * lf + x[2:, :-2]
    out[1::2, 1::2] = 9 * c + 3 * dn + 3 * rt + x[2:, 2:]
    return (out + 8) >> 4


def _filter_planes_np(cfg, y, u, v):
    s, cs = cfg["unshuffle"], cfg["unshuffle"] // 2
    height, width = y.shape
    ph, pw = (-height) % s, (-width) % s
    yp = np.pad(y, ((0, ph), (0, pw)), mode="edge")
    up = np.pad(u, ((0, ph // 2), (0, pw // 2)), mode="edge")
    vp = np.pad(v, ((0, ph // 2), (0, pw // 2)), mode="edge")
    return np.concatenate([_unshuffle_np(yp, s), _unshuffle_np(up, cs),
                           _unshuffle_np(vp, cs)]).astype(np.int64)


def int_forward_numpy(tables: dict[str, Any], y: np.ndarray, u: np.ndarray, v: np.ndarray,
                      level: int, prev: tuple[np.ndarray, ...] | None = None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The reference: uint8 planes y [H, W], u and v [H/2, W/2] -> filtered uint8 planes.
    Temporal tables also take `prev` (the previous decoded frame; the frame itself if None).
    Upscaler tables take the half-size frame and return the full-size one."""
    cfg = tables["config"]
    if cfg.get("up"):
        if y.shape[0] % 2 or y.shape[1] % 2:
            raise ValueError("the half-size frame needs even sides")
        head_in = np.concatenate([_unshuffle_np(y, 2), u[None], v[None]]).astype(np.int64) - 128
        base = np.concatenate([_unshuffle_np(bilinear2x_np(y), 4), _unshuffle_np(bilinear2x_np(u), 2),
                               _unshuffle_np(bilinear2x_np(v), 2)])
        s, cs, height, width = 4, 2, 2 * y.shape[0], 2 * y.shape[1]
    else:
        s, cs = cfg["unshuffle"], cfg["unshuffle"] // 2
        height, width = y.shape
        base = _filter_planes_np(cfg, y, u, v)
        head_in = base - 128
        if cfg.get("temporal"):
            p = _filter_planes_np(cfg, *(prev if prev is not None else (y, u, v)))
            head_in = np.concatenate([head_in, p - 128])
    planes = base
    L = tables["layers"]
    h = _requant_np(_conv_np(head_in, L["head"]["w"], pad=-128), L["head"], level, 0, ACT_MAX)
    for i in range(0, 2 * tables["blocks"], 2):
        r = _requant_np(_conv_np(h, L[f"body{i}"]["w"]), L[f"body{i}"], level,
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


def _conv_t(x: torch.Tensor, w: torch.Tensor, fp32: bool = False, pad: int = 0) -> torch.Tensor:
    """Exact integer convolution. float64: all sums are far below 2^53. fp32 (much faster on a
    GPU): every product and partial sum is an integer below 2^24 (at most 432 * 128 * 127), so
    plain fp32 multiply-adds are exact in any order; cuDNN (which may use Winograd or FFT) and
    TF32 are switched off so only such multiply-adds are used."""
    x = F.pad(x, (1, 1, 1, 1), value=pad)
    if not fp32:
        return torch.round(F.conv2d(x.double(), w)).long()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
            out = F.conv2d(x.float(), w.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return torch.round(out).long()


def _conv_i8(x: torch.Tensor, w: torch.Tensor, pad: int = 0) -> torch.Tensor:
    """Exact 3x3 convolution as an int8 matrix product with int32 sums (`torch._int_mm`, CUDA):
    exact by construction, and several times faster than `_conv_t`. x holds int8-range values
    [N, I, H, W]; w [O, I, 3, 3] holds int8 values (any dtype)."""
    n, i, h, wd = x.shape
    xp = F.pad(x.to(torch.int16), (1, 1, 1, 1), value=pad).to(torch.int8)
    cols = torch.stack([xp[:, :, dy:dy + h, dx:dx + wd] for dy in range(3) for dx in range(3)], 2)
    cols = cols.reshape(n, i * 9, h * wd).permute(0, 2, 1).reshape(n * h * wd, i * 9)
    wm = w.to(torch.int8).reshape(w.shape[0], i * 9).t()
    k = i * 9
    if k % 8:                                    # _int_mm needs k divisible by 8: pad with zeros
        extra = 8 - k % 8
        cols = F.pad(cols, (0, extra))
        wm = F.pad(wm, (0, 0, 0, extra))
    # cuBLAS (torch 2.13 + CUDA 13, RTX 5060) refuses an int8 product whose row count is not a
    # multiple of 32 (CUBLAS_STATUS_NOT_SUPPORTED; found 2026-12-18 when the upscaler's map step
    # sent 383,400 rows; 4,147,200 rows work): pad with zero rows and drop their results, which
    # leaves every real row's sums unchanged.
    rows = cols.shape[0]
    if rows % INT_MM_ROW_ALIGN:
        cols = F.pad(cols, (0, 0, 0, INT_MM_ROW_ALIGN - rows % INT_MM_ROW_ALIGN))
    out = torch._int_mm(cols.contiguous(), wm.contiguous())[:rows]
    return out.reshape(n, h, wd, -1).permute(0, 3, 1, 2).long()


INT_MM_ROW_ALIGN = 32      # row count `_conv_i8` pads its int8 product to a multiple of (see there)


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


def _filter_planes_t(cfg, y, u, v):
    s, cs = cfg["unshuffle"], cfg["unshuffle"] // 2
    height, width = y.shape[-2:]
    ph, pw = (-height) % s, (-width) % s
    y, u, v = y.double(), u.double(), v.double()
    if ph or pw:
        y = F.pad(y, (0, pw, 0, ph), mode="replicate")
        u = F.pad(u, (0, pw // 2, 0, ph // 2), mode="replicate")
        v = F.pad(v, (0, pw // 2, 0, ph // 2), mode="replicate")
    return torch.cat([F.pixel_unshuffle(y, s), F.pixel_unshuffle(u, cs),
                      F.pixel_unshuffle(v, cs)], 1).long()


@torch.no_grad()
def int_forward_torch(tt: dict[str, Any], y: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                      level: torch.Tensor, fp32: bool = False,
                      prev: tuple[torch.Tensor, ...] | None = None, int8: bool = False
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact integer network: uint8 y [N, 1, H, W], u and v [N, 1, H/2, W/2], level
    long [N] -> uint8 planes. Same numbers as `int_forward_numpy` (`fp32`: see `_conv_t`),
    with the same `prev` (temporal) and half-size input (upscaler) conventions. `int8`: the
    convolutions run as exact int8 matrix products on CUDA (`_conv_i8`)."""

    def conv(x, w, pad=0):
        return _conv_i8(x, w, pad) if int8 else _conv_t(x, w, fp32, pad)

    cfg = tt["config"]
    if cfg.get("up"):
        height, width = 2 * y.shape[-2], 2 * y.shape[-1]
        s, cs = 4, 2
        head_in = torch.cat([F.pixel_unshuffle(y.double(), 2), u.double(), v.double()], 1).long() - 128
        planes = torch.cat([F.pixel_unshuffle(bilinear2x_int(y).double(), 4),
                            F.pixel_unshuffle(bilinear2x_int(u).double(), 2),
                            F.pixel_unshuffle(bilinear2x_int(v).double(), 2)], 1).long()
    else:
        s, cs = cfg["unshuffle"], cfg["unshuffle"] // 2
        height, width = y.shape[-2:]
        planes = _filter_planes_t(cfg, y, u, v)
        head_in = planes - 128
        if cfg.get("temporal"):
            p = _filter_planes_t(cfg, *(prev if prev is not None else (y, u, v)))
            head_in = torch.cat([head_in, p - 128], 1)
    L = tt["layers"]
    h = _requant_t(conv(head_in, L["head"]["w"], pad=-128), L["head"], level, 0, ACT_MAX)
    for i in range(0, 2 * tt["blocks"], 2):
        r = _requant_t(conv(h, L[f"body{i}"]["w"]), L[f"body{i}"], level, 0, ACT_MAX)
        d = _requant_t(conv(r, L[f"body{i + 1}"]["w"]), L[f"body{i + 1}"], level)
        h = (h + d).clamp(-128, ACT_MAX)
    corr = _requant_t(conv(h.clamp(min=0), L["tail"]["w"]), L["tail"], level, shift=False)
    out = (((planes << FRAC) + corr + (1 << (FRAC - 1))) >> FRAC).clamp(0, 255).to(torch.uint8)
    ny, nc = s * s, cs * cs
    return (F.pixel_shuffle(out[:, :ny], s)[..., :height, :width],
            F.pixel_shuffle(out[:, ny:ny + nc], cs)[..., :height // 2, :width // 2],
            F.pixel_shuffle(out[:, ny + nc:], cs)[..., :height // 2, :width // 2])
