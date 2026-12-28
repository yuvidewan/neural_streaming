"""The verdict on a new filter before it ships (scripts/hybrid_new_filter.py)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_new_filter as nf  # noqa: E402


@pytest.fixture(params=["s3_c", "light_fix"], autouse=True)
def case(request):
    nf.choose(request.param)
    yield request.param
    nf.choose("s3_c")


def content(new: float = -5.0, old: float = -5.1) -> dict:
    bases = ("x264_lowdelay", "nvenc_lowlatency")
    return nf.judge_content({s: {b: nf.compare({"a": new, "b": -1.0}, {"a": old, "b": -1.0}) for b in bases} for s in ("screen720", "anim720")})


def good() -> dict:
    row = {"frames_reference": 100, "corrected": 60, "filtered": 90, "exact": True}
    return {"exact": {f"{n}_{c}": dict(row) for n in nf.s2b.EXACT for c in ("rtx", "intel")},
            "bits": {"passed": True, "models": {nf.NEW: {"passed": True}}},
            "speed": {"passed": True, "corrected": 3000, "late": 0},
            "sender": {"passed": True, "frames": 9000, "latency_max_s": 0.5, "latency_median_s": 0.1},
            "vmaf": nf.compare({"a": -5.0, "b": -6.0}, {"a": -5.1, "b": -6.1}),
            "content": content() if nf.CASE["contents"] else None}


def test_all_marks_are_needed(case):
    v = nf.judge(**good())
    assert v["passed"] and len(v["marks"]) == (4 if case == "s3_c" else 5)
    for spoil in (lambda g: g["exact"].__setitem__("new_intel", None), lambda g: g["exact"]["old_rtx"].__setitem__("exact", False),
                  lambda g: g["exact"]["new_rtx"].__setitem__("corrected", 49), lambda g: g["exact"].clear(),
                  lambda g: g["bits"].__setitem__("passed", False), lambda g: g.__setitem__("bits", None),
                  lambda g: g["speed"].__setitem__("passed", False), lambda g: g["speed"].__setitem__("corrected", 0), lambda g: g.__setitem__("speed", None),
                  lambda g: g["sender"].__setitem__("passed", False), lambda g: g.__setitem__("sender", None),
                  lambda g: g.__setitem__("vmaf", nf.compare(None, {"a": -5.0})), lambda g: g.__setitem__("content", content(new=-4.0))):
        g = copy.deepcopy(good())
        spoil(g)
        v = nf.judge(**g)
        assert not v["passed"] and sum(not m["passed"] for m in v["marks"].values()) == 1
        json.dumps(v)


def test_vmaf_neg_may_be_at_most_0_3_points_worse():
    old = {"a": -5.0, "b": -6.0}
    assert nf.compare({"a": -4.75, "b": -5.75}, old)["passed"]
    worse = nf.compare({"a": -4.6, "b": -5.7}, old)
    assert not worse["passed"] and round(worse["points_better"], 2) == -0.35


def test_every_kind_of_content_needs_every_base_and_no_clip_may_turn_from_gain_to_loss():
    assert content()["passed"] and content(new=-4.6)["passed"] and not content(new=-4.4)["passed"]      # means 0.25 and 0.35 points worse
    fine = nf.compare({"a": -5.0, "b": -2.0}, {"a": -5.0, "b": -2.0})
    turned = nf.compare({"a": -5.0, "b": 0.1}, {"a": -4.5, "b": -0.1})
    assert turned["passed"] and turned["lost"] == ["b"]                       # better on the mean, but b loses now
    v = nf.judge_content({"screen720": {"x": fine, "y": turned}, "anim720": {"x": fine, "y": fine}})
    assert not v["passed"] and v["kinds"] == {"screen720": False, "anim720": True}
    assert not nf.judge_content({"screen720": {"x": fine, "y": nf.compare(fine["new"], None)}})["passed"]      # not measured yet
    assert not nf.judge_content({})["passed"]


def test_the_new_filter_is_the_players_and_the_streams_are_its_own():
    folder = nf.hl.WEB_MODELS[nf.NEW]
    assert nf.bx.ALL[nf.NEW]["folder"] == folder and nf.bx.ALL[nf.NEW]["tables"] == nf.hl.MODELS[nf.NEW][0]
    chip, old = ("rtx", "s2b_camera.ts") if nf.NEW == "s3_c" else ("intel", "s2b_light.ts")
    assert nf.NEW in nf.s2b.EXACT["new"][0] and list(nf.s2b.SPEED) == [chip] and nf.NEW in nf.s2b.SPEED[chip][0] and nf.s2b.EXACT["old"][0] == old
    assert nf.s2b.EXACT["new"][1:] == nf.s2b.EXACT["old"][1:] == nf.s2b.SPEED[chip][1:3] == nf.CASE["size"] == nf.bx.ALL[nf.NEW]["size"]
    assert (nf.hl.SHIPPED["camera"] if chip == "rtx" else nf.hl.SMALL) in (nf.NEW, nf.OLD)
