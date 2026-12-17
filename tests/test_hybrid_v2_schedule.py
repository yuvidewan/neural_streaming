"""The phase-2 trainer's calibration schedule (scripts/hybrid_v2_train.py, 2026-12-17b)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_v2_train as tr  # noqa: E402

BUDGET = 12 * 3600.0


def due_steps(until_step: int, seconds_per_step: float = 0.0) -> list[int]:
    return [s for s in range(1, until_step + 1)
            if tr.calibration_due(s, s * seconds_per_step, BUDGET)]


def test_dense_then_every_2000_steps():
    steps = due_steps(60000)
    assert steps[:4] == [250, 500, 750, 1000]
    assert [s for s in steps if 4000 < s <= 8000] == [4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000]
    assert [s for s in steps if 8000 < s <= 16000] == list(range(9000, 16001, 1000))
    assert [s for s in steps if s > 16000] == list(range(18000, 60001, 2000))
    gaps = [b - a for a, b in zip(steps, steps[1:])]
    assert max(gaps) == 2000                 # never the 43,000-step gap that broke run 2


def test_no_calibration_from_50_percent_of_the_hours():
    per_step = BUDGET / 800000               # 800k steps in the run: 50% at step 400,000
    steps = due_steps(800000, per_step)
    assert steps[-1] < 400000 and steps[-1] >= 398000
    assert not tr.calibration_due(402000, 402000 * per_step, BUDGET)
