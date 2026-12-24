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


# --------------------------------------------------------------------------------------------
# fewer side messages (docs/PLAN_more_savings.md, step 1)
# --------------------------------------------------------------------------------------------

MESSAGE_BYTES = 30             # a level message, start code included, is 29 to 31 bytes
DB_IS_WORTH = 0.18             # 1 dB of quality is worth about 18% of the bits (H.264, 20 to 44)
RATE_WINDOW = 120              # frames the mean size is taken over
KEY_PERIOD = 60                # frames a key frame is spread over until the real distance is known


class StickyLevel:
    """Stay on the level in force until the summed loss of staying is worth more than a message.

    The old rule changed the level whenever another one was a little better; with B-frames that
    was almost every frame, and the messages cost up to 2 points of BD-rate. Here every frame
    adds (best score - score of staying), turned into bytes, to a debt; when the debt exceeds
    one message, the sender switches to the best level of that frame and the debt starts again.
    Frames that carry a message anyway (IDR frames, a new correction) choose freely.

    It looks only at the frame itself and at frames already sent, in decode order, so a live
    sender can use it. The level in force must be among the scored ones: `levels` adds it to
    the rule's candidates, which makes at most 4 filter runs per frame (gate H1's limit)."""

    def __init__(self, message_bytes: float = MESSAGE_BYTES, db_is_worth: float = DB_IS_WORTH,
                 window: int = RATE_WINDOW) -> None:
        self.message_bytes, self.db_is_worth, self.window = message_bytes, db_is_worth, window
        self.last: int | None = None
        self.debt = 0.0
        self.sizes: list[int] = []                           # of the frames that are not key frames
        self.key_bytes, self.since_key, self.period = 0, 0, KEY_PERIOD
        self.keys = 0

    def levels(self, tried: list[int]) -> list[int]:
        """The levels to score: the rule's candidates and the one in force."""
        extra = [] if self.last in (None, OFF, *tried) else [self.last]
        return sorted([*tried, *extra])

    def mean_bytes(self) -> float:
        """Bytes per frame to expect. A key frame is many times larger than the others, so it is
        spread over the distance between key frames; a plain mean over the first few frames was
        up to 12 times too high."""
        rest = sum(self.sizes) / len(self.sizes) if self.sizes else 0.0
        return rest + self.key_bytes / self.period

    def _saw(self, frame_bytes: int, key: bool) -> None:
        if key:
            if self.keys:
                self.period = max(self.since_key, 1)
            self.key_bytes, self.since_key, self.keys = int(frame_bytes), 0, self.keys + 1
        else:
            self.sizes = [*self.sizes[-(self.window - 1):], int(frame_bytes)]
        self.since_key += 1

    def choose(self, scores: dict[int, float], free: bool, frame_bytes: int, key: bool | None = None) -> int:
        """`scores`: 6*PSNR_Y + PSNR_U + PSNR_V per level (OFF included); `free`: this frame
        carries a message anyway; `frame_bytes`: the size of the frame's access unit; `key`: it is
        an IDR frame (as `free` if not given)."""
        self._saw(frame_bytes, free if key is None else key)
        best = pick(scores)
        if self.last is None or free or self.last not in scores:
            self.last, self.debt = best, 0.0
            return best
        loss_db = max(scores[best] - scores[self.last], 0.0) / sum(WEIGHTS)
        self.debt += loss_db * self.db_is_worth * self.mean_bytes()
        if self.debt > self.message_bytes:
            self.last, self.debt = best, 0.0
        return self.last
