"""The fixed pilot's four-base camera comparison (scripts/hybrid_pilot_fix.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_pilot_fix as pf  # noqa: E402


def test_compare_counts_bases_and_worse_videos():
    old = {b: {"A": -5.0, "B": -6.0} for b in pf.BASES}
    new = {b: {"A": -5.5, "B": -6.5} for b in pf.BASES}
    new["nvenc_lowlatency"] = {"A": -4.0, "B": -6.5}       # A worse, mean worse (-5.25 vs -5.5)
    c = pf.compare(old, new)
    assert c["bases_better"] == 3 and c["videos_worse"] == 1
    r = c["bases"]["x264_lowdelay"]
    assert abs(r["points_ahead"] - 0.5) < 1e-9 and r["h4_bar"] == -8.0 and r["videos_worse"] == []
    assert c["bases"]["nvenc_lowlatency"]["videos_worse"] == ["A"]
    t = pf.text(c)
    assert "better on 3 of 4 bases; 1 base-video pairs worse" in t and "[gate H4 camera bar -5.0%]" in t
