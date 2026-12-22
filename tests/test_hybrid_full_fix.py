"""full_fix next to the shipped filters (scripts/hybrid_full_fix.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_full_fix as ff  # noqa: E402


def rates(settings):
    r = {}
    for s, b in settings:
        r[("full", b, s)] = {"A": -2.0, "B": -4.0}
        r[("full_fix", b, s)] = {"A": -3.0, "B": -5.0}
        if s == "camera1080":
            r[("pilot", b, s)] = {"A": -6.0, "B": -4.0}
    return r


def test_compare_signs_bars_and_worse_pairs():
    r = rates(ff.TRAINED)
    r[("full_fix", "x264_default", "screen")] = {"A": 0.5, "B": -9.0}         # mean -4.25, a clip above 0
    c = ff.compare(r)
    cam = c["settings"]["camera1080/x264_lowdelay"]
    assert abs(cam["points_ahead"] - 1.0) < 1e-9 and abs(cam["points_ahead_of_pilot"] + 1.0) < 1e-9
    assert not cam["h4_bar_met"]                                             # -4.0 against -8.0
    bad = c["settings"]["screen/x264_default"]
    assert bad["videos_worse"] == ["A"] and not bad["h4_bar_met"]            # the mean alone is not enough
    assert c["settings"]["anim/x264_lowdelay"]["h4_bar_met"] and "pilot" not in bad
    assert (c["settings_better"], c["pairs"], c["pairs_worse"], c["h4_bars_met"]) == (12, 24, 1, 7)
    t = ff.text(c, "T")
    assert t.startswith("T (BD-rate") and "better than shipped v2 on 12 of 12 settings; 1 of 24" in t


def test_the_checks_use_qsv_with_its_own_camera_bar():
    c = ff.compare(rates(ff.QSV), ff.QSV)
    assert list(c["settings"]) == ["camera1080/qsv_lowdelay", "screen/qsv_lowdelay", "anim/qsv_lowdelay"]
    assert c["settings"]["camera1080/qsv_lowdelay"]["h4_bar_met"]            # -4.0 against -3.0
    assert (c["settings_better"], c["h4_bars_met"], c["pairs"]) == (3, 3, 6)


def test_vmaf_neg_is_lower_is_better_with_a_zero_bar():
    t = ff.vmaf_text(ff.row({"A": -4.0, "B": -5.0}, {"A": -1.0, "B": 2.0}))
    assert "shipped v2 -4.50%  full_fix +0.50% (-5.00)  [gate H4 bar 0%: missed]" in t
    assert "bar 0%: met" in ff.vmaf_text(ff.row({"A": 1.0}, {"A": -1.0}))
