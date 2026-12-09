"""The sender's level choice (docs/PLAN_hybrid.md, gate H1 and amendment 1a).

The pilot's sender ran the filter at all 15 levels on every frame. The cheap rule predicts a
level from the frame's QP (read from the H.264 stream by `nvc.hybrid.h264`) and tries only
that level, its two neighbours and "off".
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Iterable

import torch

from nvc.hybrid.filter import LEVELS, OFF, PostFilter, _plane_psnr, to_uint8

MAX_QP = 51
WEIGHTS = (6.0, 1.0, 1.0)


@torch.no_grad()
def score_levels(model, src: tuple[torch.Tensor, ...], dec: tuple[torch.Tensor, ...],
                 levels: Iterable[int] = range(LEVELS)):
    """Filter one frame at `levels` and score every candidate against the source. `model` is a
    float `PostFilter` (output rounded to 8 bits) or a function (y, u, v, level) on uint8 planes.
    `src`, `dec`: uint8 planes [1, 1, ., .]. Returns (the candidate uint8 planes, with "off"
    last, and their per-plane PSNR [len(levels) + 1, 3])."""
    levels = list(levels)
    k = len(levels)
    lv = torch.tensor(levels, device=dec[0].device)
    if isinstance(model, torch.nn.Module):
        inputs = [p.float().div(255.0).expand(k, -1, -1, -1) for p in dec]
        out = [to_uint8(o) for o in model(*inputs, lv)]
    else:                          # a function on uint8 planes, e.g. the integer filter
        out = model(*[p.expand(k, -1, -1, -1) for p in dec], lv)
    cand = [torch.cat([o, d], 0) for o, d in zip(out, dec)]
    psnr = torch.stack([_plane_psnr(s.expand(k + 1, -1, -1, -1), c)
                        for s, c in zip(src, cand)], 1)
    return cand, psnr


def weighted(psnr_row) -> float:
    return sum(w * float(p) for w, p in zip(WEIGHTS, psnr_row))


def pick(scores: dict[int, float]) -> int:
    """The pilot's tie rule: "off" unless a level is strictly better, then the lowest level
    among equals. `scores` maps a level (0..14) or OFF to 6*PSNR_Y + PSNR_U + PSNR_V."""
    best = OFF
    for level in sorted(k for k in scores if k != OFF):
        if scores[level] > scores[best] + 1e-9:
            best = level
    return best


def candidates(level: int) -> list[int]:
    """The rule's levels around a predicted level (clipped, duplicates dropped)."""
    return sorted({min(max(level + d, 0), LEVELS - 1) for d in (-1, 0, 1)})


def fit_map(observations: Iterable[tuple[float, int]]) -> dict[str, Any]:
    """Amendment 1a: per integer QP the median winning level (frames where "off" won are left
    out); a QP with no frames takes the level of the nearest QP that has some (the lower QP on
    a tie); then the map is made non-decreasing."""
    by_qp: dict[int, list[int]] = {}
    for qp, level in observations:
        if level == OFF:
            continue
        by_qp.setdefault(int(round(qp)), []).append(int(level))
    if not by_qp:
        raise ValueError("no frames to fit")
    fitted = {qp: statistics.median_low(v) for qp, v in by_qp.items()}
    table = []
    for qp in range(MAX_QP + 1):
        nearest = min(fitted, key=lambda q: (abs(q - qp), q))
        table.append(fitted[nearest])
    for qp in range(1, MAX_QP + 1):
        table[qp] = max(table[qp], table[qp - 1])
    return {"map": table, "frames_per_qp": {str(q): len(v) for q, v in sorted(by_qp.items())},
            "median_per_qp": {str(q): fitted[q] for q in sorted(fitted)}}


def load_map(path: Path) -> list[int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["map"]


def predicted_level(table: list[int], qp: float) -> int:
    return table[min(max(int(round(qp)), 0), MAX_QP)]
