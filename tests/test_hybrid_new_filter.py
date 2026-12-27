"""The verdict on a new filter before it ships (scripts/hybrid_new_filter.py)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_new_filter as nf  # noqa: E402


def good() -> dict:
    row = {"frames_reference": 100, "corrected": 60, "filtered": 90, "exact": True}
    return {"exact": {f"{n}_{c}": dict(row) for n in nf.s2b.EXACT for c in ("rtx", "intel")},
            "bits": {"passed": True, "models": {nf.NEW: {"passed": True}}},
            "speed": {"passed": True, "corrected": 3000, "late": 0},
            "sender": {"passed": True, "frames": 9000, "latency_max_s": 0.5, "latency_median_s": 0.1},
            "vmaf": nf.judge_neg({"a": -5.0, "b": -6.0}, {"a": -5.1, "b": -6.1})}


def test_all_four_marks_are_needed():
    v = nf.judge(**good())
    assert v["passed"] and len(v["marks"]) == 4
    for spoil in (lambda g: g["exact"].__setitem__("new_intel", None), lambda g: g["exact"]["old_rtx"].__setitem__("exact", False),
                  lambda g: g["exact"]["new_rtx"].__setitem__("corrected", 49), lambda g: g["exact"].clear(),
                  lambda g: g["bits"].__setitem__("passed", False), lambda g: g.__setitem__("bits", None),
                  lambda g: g["speed"].__setitem__("passed", False), lambda g: g["speed"].__setitem__("corrected", 0), lambda g: g.__setitem__("speed", None),
                  lambda g: g["sender"].__setitem__("passed", False), lambda g: g.__setitem__("sender", None),
                  lambda g: g.__setitem__("vmaf", {"passed": False, "complete": False})):
        g = copy.deepcopy(good())
        spoil(g)
        v = nf.judge(**g)
        assert not v["passed"] and sum(not m["passed"] for m in v["marks"].values()) == 1
        json.dumps(v)


def test_vmaf_neg_may_be_at_most_0_3_points_worse():
    old = {"a": -5.0, "b": -6.0}
    assert nf.judge_neg({"a": -4.75, "b": -5.75}, old)["passed"]
    worse = nf.judge_neg({"a": -4.6, "b": -5.7}, old)
    assert not worse["passed"] and round(worse["points_better"], 2) == -0.35


def test_the_new_filter_is_the_players_and_the_streams_are_its_own():
    folder = nf.hl.WEB_MODELS[nf.NEW]
    assert nf.bx.ALL[nf.NEW]["folder"] == folder and nf.bx.ALL[nf.NEW]["tables"] == nf.hl.MODELS[nf.NEW][0]
    assert nf.NEW in nf.s2b.EXACT["new"][0] and nf.NEW in nf.s2b.SPEED["rtx"][0] and nf.s2b.EXACT["old"][0] == "s2b_camera.ts"
    assert nf.hl.SHIPPED["camera"] in (nf.NEW, nf.OLD)
