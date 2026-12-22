"""full_fix next to the shipped filters (scripts/hybrid_full_fix.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_full_fix as ff  # noqa: E402


def test_compare_signs_bars_and_worse_pairs():
    rates = {}
    for s in ff.SETS:
        for b in ff.BASES:
            rates[("full", b, s)] = {"A": -2.0, "B": -4.0}
            rates[("full_fix", b, s)] = {"A": -3.0, "B": -5.0}
            if s == "camera1080":
                rates[("pilot", b, s)] = {"A": -6.0, "B": -4.0}
    rates[("full_fix", "x264_default", "screen")] = {"A": 0.5, "B": -9.0}     # mean -4.25, a clip above 0
    c = ff.compare(rates)
    cam = c["settings"]["camera1080/x264_lowdelay"]
    assert abs(cam["points_ahead"] - 1.0) < 1e-9 and abs(cam["points_ahead_of_pilot"] + 1.0) < 1e-9
    assert not cam["h4_bar_met"]                                             # -4.0 against -8.0
    bad = c["settings"]["screen/x264_default"]
    assert bad["videos_worse"] == ["A"] and not bad["h4_bar_met"]            # the mean alone is not enough
    assert c["settings"]["anim/x264_lowdelay"]["h4_bar_met"] and "pilot" not in bad
    assert (c["settings_better"], c["pairs"], c["pairs_worse"], c["h4_bars_met"]) == (12, 24, 1, 7)
    assert "better than shipped v2 on 12 of 12 settings; 1 of 24 base-video pairs worse" in ff.text(c)
