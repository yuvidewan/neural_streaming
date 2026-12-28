"""Bit-exactness verdict for the kept filters (scripts/hybrid_bitexact.py)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_bitexact as bx  # noqa: E402

SHA = {"pilot": "p", "full": "f", "light": "l"}


def web(model, gpu, rows=None):
    vendor = bx.GPUS[gpu]
    rows = rows or [{"level": f % 15, "in": f"i{f}", "out": f"o{f}"} for f in range(96)]
    return {"gpu": {"vendor": vendor}, "model": {"sha256": SHA[model]},
            "streams": {f"s{k}": copy.deepcopy(rows) for k in range(52)}}


def report(bad_out=0, frames=bx.FRAMES):
    return {"frames": frames, "decode_mismatch": 0, "filter_mismatch": bad_out,
            "bit_exact": bad_out == 0 and frames > 0}


def full_set():
    webs = {(m, g): web(m, g) for m in bx.MODELS for g in bx.GPUS}
    reps = {(m, g): report() for m in bx.MODELS for g in bx.GPUS}
    return webs, reps


def test_all_exact_passes():
    v = bx.judge(*full_set(), SHA)
    assert v["complete"] and v["passed"]
    assert "PASSED" in bx.text(v)


def test_a_reference_mismatch_fails():
    webs, reps = full_set()
    reps[("light", "rtx")] = report(bad_out=1)
    v = bx.judge(webs, reps, SHA)
    assert v["complete"] and not v["passed"] and not v["models"]["light"]["passed"]


def test_gpus_disagreeing_on_one_frame_fails():
    webs, reps = full_set()
    webs[("full", "rtx")]["streams"]["s3"][7]["out"] = "other"
    v = bx.judge(webs, reps, SHA)
    assert v["models"]["full"]["intel_vs_rtx_frames_differ"] == 1 and not v["passed"]


def test_missing_or_wrong_runs_are_incomplete():
    webs, reps = full_set()
    webs[("pilot", "intel")]["model"]["sha256"] = "x"
    reps[("full", "rtx")] = None
    webs[("light", "rtx")]["gpu"]["vendor"] = "intel"
    v = bx.judge(webs, reps, SHA)
    assert not v["complete"] and not v["passed"]
    assert v["models"]["pilot"]["problems"] == ["intel: wrong model"]
    assert v["models"]["full"]["problems"] == ["rtx: reference report missing"]
    assert v["models"]["light"]["problems"] == ["rtx: ran on intel"]
    assert "INCOMPLETE" in bx.text(v)


def test_pages():
    p = bx.page("light", "intel")
    assert "mode=verify" in p and "model=model_light" in p and "verify_all_720p.json" in p
    assert p.endswith("name=bx_light_intel")


def test_a_candidate_is_judged_alone_and_does_not_touch_the_kept_verdict():
    sha = {"pilot_fix": "pf"}
    rows = [{"level": f % 15, "in": f"i{f}", "out": f"o{f}"} for f in range(96)]
    webs = {("pilot_fix", g): {"gpu": {"vendor": bx.GPUS[g]}, "model": {"sha256": "pf"},
                               "streams": {f"s{k}": copy.deepcopy(rows) for k in range(52)}}
            for g in bx.GPUS}
    reps = {("pilot_fix", g): report() for g in bx.GPUS}
    v = bx.judge(webs, reps, sha, ["pilot_fix"])
    assert v["passed"] and list(v["models"]) == ["pilot_fix"]
    assert bx.text(v).startswith("BIT-EXACTNESS OF pilot_fix (both GPUs): PASSED")
    assert bx.verdict_stem(["pilot_fix"]) == "bitexact_verdict_pilot_fix"
    assert bx.verdict_stem(list(bx.MODELS)) == "bitexact_verdict"
    assert "pilot_fix" not in bx.MODELS and "model=model_pilot_fix" in bx.page("pilot_fix", "rtx")
    assert bx.text(bx.judge(*full_set(), SHA)).startswith("BIT-EXACTNESS OF THE KEPT FILTERS")


def test_the_candidates_use_the_kept_filters_streams_and_their_own_tables():
    assert list(bx.CANDIDATES) == ["pilot_fix", "full_fix", "s3_c", "light_fix"] and not set(bx.CANDIDATES) & set(bx.MODELS)
    for model in bx.CANDIDATES:
        m = bx.ALL[model]
        assert {k: m[k] for k in ("list", "streams", "size")} == \
            {k: bx.MODELS["light" if model.startswith("light") else "full"][k] for k in ("list", "streams", "size")}
        assert m["folder"] == f"model_{model}" and bx.verdict_stem([model]) == f"bitexact_verdict_{model}"
    assert len({m["tables"] for m in bx.ALL.values()}) == len(bx.ALL)
    assert bx.page("full_fix", "intel").endswith("name=bx_full_fix_intel")
