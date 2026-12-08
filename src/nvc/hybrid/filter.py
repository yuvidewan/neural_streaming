"""The learned post-filter of docs/PLAN_hybrid_pilot.md.

It runs at the receiver on each decoded H.264 frame, in 8-bit YUV 4:2:0, outside the prediction
loop. Luma is pixel-unshuffled by `unshuffle` (4 by default) and chroma by half that, so every
plane meets at 1/4 of the luma resolution, where a small residual CNN predicts a correction.
One model covers every strength level: the level (0..14) picks a per-channel scale and shift
after each body convolution. The sender tries every level and "off" per frame and sends the
best as a 4-bit side message (`OFF` = 15 means no filtering).

Budget (enforced by tests/test_hybrid_filter.py): at most 10,000 multiply-adds per luma pixel
for one frame at 1920x1080, counted with PyTorch's FLOP counter, MAC = FLOP / 2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "hybrid_pilot.json"
LEVELS = 15          # strengths 0..14
OFF = 15             # the side message's 16th value: no filtering
SIDE_BITS = 4        # per frame
CRF_RANGE = (18, 46)
DEFAULT_CONFIG: dict[str, Any] = {"unshuffle": 4, "channels": 48, "body": 6, "tail_init_std": 0.0}


def crf_level(crf: int) -> int:
    """The training label of a CRF: its bucket of two, clamped to 0..14 (plan, "Training")."""
    return int(min(max((crf - CRF_RANGE[0]) // 2, 0), LEVELS - 1))


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else {}
    return {k: data.get(k, v) for k, v in DEFAULT_CONFIG.items()}


class PostFilter(nn.Module):
    """forward(y, u, v, level) -> (y', u', v'), all float in [0, 1].

    y [N, 1, H, W], u and v [N, 1, H/2, W/2], level long [N] in 0..14. Any even H and W: the
    planes are padded (replicate) to a multiple of the unshuffle factor and cropped back.
    With `tail_init_std` 0 the last layer starts at zero, so an untrained filter returns its
    input unchanged; a small random start (amendment 1) trains much better."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = dict(DEFAULT_CONFIG, **(config or {}))
        if cfg["unshuffle"] not in (2, 4) or cfg["body"] % 2:
            raise ValueError(f"need unshuffle 2 or 4 and an even body depth, got {cfg}")
        self.config = cfg
        self.s = cfg["unshuffle"]
        self.cs = self.s // 2                          # chroma factor
        c = cfg["channels"]
        self.planes = self.s * self.s + 2 * self.cs * self.cs
        self.head = nn.Conv2d(self.planes, c, 3, padding=1)
        self.body = nn.ModuleList(nn.Conv2d(c, c, 3, padding=1) for _ in range(cfg["body"]))
        self.tail = nn.Conv2d(c, self.planes, 3, padding=1)
        if cfg["tail_init_std"] > 0:
            nn.init.normal_(self.tail.weight, std=cfg["tail_init_std"])
        else:
            nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)
        # one (scale, shift) pair per channel for the head and for the first conv of each
        # residual block; stored as offsets from (1, 0), so they start neutral
        self.film_layers = 1 + cfg["body"] // 2
        self.film = nn.Embedding(LEVELS, self.film_layers * 2 * c)
        nn.init.zeros_(self.film.weight)

    def _modulate(self, h: torch.Tensor, film: torch.Tensor, i: int) -> torch.Tensor:
        scale, shift = film[:, i, 0], film[:, i, 1]
        return h * (1.0 + scale) + shift

    def forward(self, y: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                level: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, _, height, width = y.shape
        ph, pw = (-height) % self.s, (-width) % self.s
        if ph or pw:
            y = F.pad(y, (0, pw, 0, ph), mode="replicate")
            u = F.pad(u, (0, pw // 2, 0, ph // 2), mode="replicate")
            v = F.pad(v, (0, pw // 2, 0, ph // 2), mode="replicate")
        x = torch.cat([F.pixel_unshuffle(y, self.s), F.pixel_unshuffle(u, self.cs),
                       F.pixel_unshuffle(v, self.cs)], 1)
        c = self.config["channels"]
        film = self.film(level).view(n, self.film_layers, 2, c, 1, 1)
        h = F.relu(self._modulate(self.head(x), film, 0))
        for b in range(0, len(self.body), 2):
            r = F.relu(self._modulate(self.body[b](h), film, 1 + b // 2))
            h = h + self.body[b + 1](r)
        out = x + self.tail(F.relu(h))
        ny = self.s * self.s
        nc = self.cs * self.cs
        y2 = F.pixel_shuffle(out[:, :ny], self.s)
        u2 = F.pixel_shuffle(out[:, ny:ny + nc], self.cs)
        v2 = F.pixel_shuffle(out[:, ny + nc:], self.cs)
        return (y2[..., :height, :width], u2[..., :height // 2, :width // 2],
                v2[..., :height // 2, :width // 2])


def count_macs(fn: Callable[[], Any]) -> int:
    """Multiply-adds of everything `fn` runs: PyTorch's FLOP counter / 2 (as in the budget
    pilot, nvc.pilot.model.count_macs)."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops() // 2


def macs_per_pixel(model: PostFilter, height: int = 1080, width: int = 1920) -> float:
    """Receiver MAC per luma pixel for one frame at one level."""
    device = next(model.parameters()).device
    y = torch.zeros(1, 1, height, width, device=device)
    u = torch.zeros(1, 1, height // 2, width // 2, device=device)
    level = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        return count_macs(lambda: model(y, u, u.clone(), level)) / (height * width)


# --------------------------------------------------------------------------------------------
# uint8 4:2:0 frames <-> tensors, and the per-frame choice
# --------------------------------------------------------------------------------------------


def planes_to_tensors(y, u, v, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """uint8 numpy planes [n, h, w] / [n, h/2, w/2] -> float tensors [n, 1, ., .] in [0, 1]."""
    def t(a):
        return torch.from_numpy(a).to(device).float().unsqueeze(1).div_(255.0)
    return t(y), t(u), t(v)


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    return x.mul(255.0).round_().clamp_(0, 255).to(torch.uint8)


def _plane_psnr(ref: torch.Tensor, dist: torch.Tensor, cap: float = 100.0) -> torch.Tensor:
    """Per-image PSNR of uint8 planes [k, 1, h, w] -> [k], capped like fair.PSNR_CAP."""
    diff = ref.float() - dist.float()
    mse = (diff * diff).mean((1, 2, 3))
    psnr = 10.0 * torch.log10(255.0 ** 2 / mse)
    return torch.nan_to_num(psnr, posinf=cap).clamp(max=cap)


@torch.no_grad()
def choose_frame(model: PostFilter, src: tuple[torch.Tensor, ...], dec: tuple[torch.Tensor, ...],
                 levels: int = LEVELS) -> tuple[int, tuple[torch.Tensor, ...], list[float]]:
    """The sender's choice for one frame. `src` and `dec` are uint8 planes [1, 1, ., .] on the
    model's device. Every level and "off" is scored by the frame's share of the fair score,
    6 * PSNR_Y + PSNR_U + PSNR_V, and the best wins (ties go to "off", then the lower level).
    Returns (choice in 0..14 or OFF, its uint8 planes, the 16 scores with OFF last)."""
    k = levels
    inputs = [p.float().div(255.0).expand(k, -1, -1, -1) for p in dec]
    out = model(*inputs, torch.arange(k, device=dec[0].device))
    cand = [torch.cat([to_uint8(o), d], 0) for o, d in zip(out, dec)]     # off is index k
    score = sum(w * _plane_psnr(s.expand(k + 1, -1, -1, -1), c)
                for w, s, c in zip((6.0, 1.0, 1.0), src, cand))
    scores = score.tolist()
    best = k
    for i in range(k):
        if scores[i] > scores[best] + 1e-9:
            best = i
    choice = OFF if best == k else best
    return choice, tuple(c[best:best + 1] for c in cand), scores
