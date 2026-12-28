"""Gate S4's verdict and the frozen files (scripts/hybrid_s4.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_live as hl  # noqa: E402
import hybrid_s4 as s4  # noqa: E402
import hybrid_v2_eval as ev  # noqa: E402

CHECKS = {"exact": True}


def good() -> dict:
    return {f"{s}/{b}": {"a": -8.5, "b": -8.1} for s, b in s4.NEEDED}


def test_the_filters_are_the_shipped_ones_and_the_bars_are_gate_h4s():
    heights = {"camera1080": 1080, "cut": 1080, "screen": 1080, "anim": 858, "camera720": 720, "camera480": 480, "screen720": 720, "anim720": 536}
    kind = {"cut": "camera", "anim": "animation"}
    for name, filter_name in s4.FILTERS.items():
        content = name.rstrip("0123456789")
        assert filter_name == hl.shipped_model(kind.get(content, content), heights[name])
    assert s4.CAMERA == ev.H4_CAMERA and s4.CONTENT_BASES == tuple(ev.TRAINED)
    assert set(s4.NEW) < set(s4.NEEDED) and len(s4.NEEDED) == len(set(s4.NEEDED)) == 39


def test_every_bar_counts_on_the_mean_and_on_the_clips():
    v = s4.judge(good(), CHECKS)
    assert v["passed"] and not v["losses"] and v["results_counted"] == 78 and sum(r["counts"] for r in v["table"].values()) == 15
    for key, per, failed in [("camera1080/x264_lowdelay", {"a": -9.0, "b": -6.9}, ["camera1080/x264_lowdelay"]),      # mean -7.95
                             ("camera1080/qsv_lowdelay", {"a": -2.9, "b": -3.0}, ["camera1080/qsv_lowdelay"]),
                             ("screen/nvenc_lowlatency", {"a": -8.0, "b": 0.1}, ["screen/nvenc_lowlatency"]),         # a clip that loses
                             ("anim/x264_default", {"a": -3.0, "b": -2.9}, ["anim/x264_default"]),
                             ("camera480/x264_lowdelay", {"a": -9.0, "b": -0.9}, ["light"]),                          # a clip above -1%
                             (f"camera1080/{s4.VISUAL}", {"a": -1.0, "b": 1.1}, [f"camera1080/{s4.VISUAL}"])]:
        assert s4.judge(good() | {key: per}, CHECKS)["failed"] == failed, key
    camera = s4.judge(good() | {"camera1080/x264_default": {"a": -12.0, "b": 0.5}}, CHECKS)
    assert camera["passed"] and list(camera["losses"]) == ["camera1080/x264_default/b"]     # H4 has no bar on a camera clip: reported
    assert s4.judge(good() | {"screen/qsv_lowdelay": {"a": 1.0, "b": 1.0}}, CHECKS)["passed"]     # reported, as in gate H4


def test_nothing_missing_passes():
    v = s4.judge(good() | {"anim720/qsv_lowdelay": None}, CHECKS)
    assert not v["complete"] and not v["passed"] and v["missing"] == ["anim720/qsv_lowdelay"]
    v = s4.judge(good() | {"camera480/x264_lowdelay": None}, CHECKS)
    assert not v["passed"] and v["missing"] == ["camera480/x264_lowdelay", "light"]
    v = s4.judge(good(), {"exact": False})
    assert v["complete"] and not v["passed"] and v["failed"] == ["exact"]


def test_a_repeated_score_must_be_the_same():
    arm = {"state": [1, 2], "side_bytes": 60, "bpp": 0.1, "psnr_yuv": 40.0}
    a = {"value": 32, "bytes": 1000, "sent": [[3, 106]], "sticky": dict(arm), "corrected": dict(arm)}
    assert s4.same(a, {**a, "sent": [(3, 106)]})
    for other in ({"bytes": 1001}, {"sent": []}, {"corrected": {**arm, "state": [1, 1]}}, {"corrected": {**arm, "psnr_yuv": 40.00001}}, {"sticky": {**arm, "side_bytes": 61}}):
        assert not s4.same(a, {**a, **other})


@pytest.mark.skipif(not s4.FROZEN.is_file(), reason="nothing is frozen yet")
def test_the_frozen_files_have_not_changed():
    """docs/PLAN_more_savings.md, step 4. If this fails, a frozen file was changed: it needs the user's yes and gate S4 again."""
    frozen = json.loads(s4.FROZEN.read_text(encoding="utf-8"))["sha256"]
    assert set(frozen) == set(s4.frozen_files())
    assert {n: s4.fingerprint(n) for n in frozen} == frozen
