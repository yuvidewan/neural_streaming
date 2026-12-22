"""Gate H3 rerun verdict (scripts/hybrid_h3.py): validity checks and the unchanged bars."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_h3 as h3  # noqa: E402

EXP = {"streams": {"720p": "s720", "1080p": "s1080"},
       "sizes": {"720p": [1280, 720], "1080p": [1920, 1080]},
       "models": {"model_light": "light", "model_full": "full", "model": "pilot"}}


def run(name, dropped=0, **over):
    r = h3.RUNS[name]
    fps = r["fps"]
    frames = 60 * fps
    out = {"paced": r["paced"], "fps": fps, "seconds": 60, "level": 6,
           "delay_frames": 100 * fps // 1000, "inflight": 2,
           "size": EXP["sizes"][r["size"]], "decoded_size": EXP["sizes"][r["size"]],
           "stream": {"sha256": EXP["streams"][r["size"]]},
           "model": {"folder": "x", "channels": 32, "kind": "filter",
                     "sha256": ("light" if r["size"] == "720p" else "full") if r["model"] == "auto"
                     else "pilot", "rule": "auto: light" if r["model"] == "auto" else "fixed"},
           "decoder": {"rule": "probe", "pick": "prefer-software"},
           "gpu": {"vendor": r["gpu"], "architecture": "a"},
           "visible_at_start": True, "hidden_during_run": False,
           "frames": frames, "dropped": dropped, "dropped_pct": 100 * dropped / frames,
           "throughput_fps": fps, "latency_median_ms": 20.0, "latency_p95_ms": 30.0,
           "latency_max_ms": 40.0, "user_agent": "test"}
    out.update(over)
    return out


def all_runs(**drops):
    return {n: run(n, dropped=drops.get(n, 0)) for n in h3.RUNS}


def test_passes_when_both_gated_runs_drop_under_one_percent():
    v = h3.verdict(all_runs(h3r_720p_intel=17, h3r_1080p_rtx=35), EXP)
    assert v["complete"] and v["passed"]
    assert "PASSED" in h3.text(v)


def test_one_percent_dropped_fails():
    v = h3.verdict(all_runs(h3r_720p_intel=18), EXP)          # 18 / 1800 = 1.00%
    assert v["complete"] and not v["passed"] and v["gates"] == {"intel": False, "rtx": True}


def test_the_reported_pilot_run_never_gates():
    v = h3.verdict(all_runs(h3r_1080p_rtx_pilot=3600), EXP)
    assert v["passed"] and v["runs"]["h3r_1080p_rtx_pilot"]["passed"] is False


def test_invalid_runs_leave_the_gate_incomplete():
    runs = all_runs()
    runs["h3r_720p_intel"] = run("h3r_720p_intel", hidden_during_run=True)
    runs["h3r_1080p_rtx"] = run("h3r_1080p_rtx", model={"sha256": "pilot", "rule": "fixed"})
    v = h3.verdict(runs, EXP)
    assert not v["complete"] and not v["passed"]
    assert v["runs"]["h3r_720p_intel"]["problems"] == ["page hidden during the run"]
    assert set(v["runs"]["h3r_1080p_rtx"]["problems"]) == {"model", "model rule"}
    assert "INCOMPLETE" in h3.text(v)


def test_wrong_stream_delay_or_missing_run_is_invalid():
    runs = all_runs()
    runs["h3r_720p_intel"] = run("h3r_720p_intel", stream={"sha256": "other"}, delay_frames=2)
    runs["h3r_1080p_rtx"] = None
    v = h3.verdict(runs, EXP)
    assert set(v["runs"]["h3r_720p_intel"]["problems"]) == {"stream bytes",
                                                            "display delay or frames in flight"}
    assert v["runs"]["h3r_1080p_rtx"]["problems"] == ["missing"]


def test_urls_follow_the_protocol():
    u = h3.url("h3r_720p_intel")
    for part in ("stream=/scratch/h3_720p.264", "seconds=60", "paced=1", "fps=30", "delay=3",
                 "inflight=2", "level=6", "model=auto", "decoder=probe", "name=h3r_720p_intel"):
        assert part in u
    assert "fps=60&delay=6" in h3.url("h3r_1080p_rtx") and "model=model&" in h3.url("h3r_1080p_rtx_pilot")


def test_the_candidate_is_reported_next_to_the_pilot_and_never_gated():
    exp = {**EXP, "models": {**EXP["models"], "model_pilot_fix": "pf"}}
    names = h3.CANDIDATE_REPORT["pilot_fix"][1]
    runs = {n: run(n) for n in names if n in h3.RUNS}
    for n in [n for n in names if n in h3.CANDIDATE_RUNS]:
        h3.RUNS[n] = h3.CANDIDATE_RUNS[n]          # run() reads h3.RUNS
        try:
            runs[n] = run(n, model={"folder": "model_pilot_fix", "channels": 48, "sha256": "pf",
                                    "rule": "fixed"}, dropped=40 if n.endswith("fix") else 0)
        finally:
            del h3.RUNS[n]
    v = h3.candidate(runs, exp)
    assert v["complete"] and "gates" not in v and "passed" not in v
    assert v["runs"]["h3r_1080p_rtx_pilot_fix"]["passed"] is False      # 40 / 3600 = 1.1%
    assert v["runs"]["h3r_1080p_rtx_pilot"]["passed"] is True
    assert "model=model_pilot_fix&" in h3.url("h3r_1080p_rtx_pilot_fix")
    assert set(h3.RUNS) & set(h3.CANDIDATE_RUNS) == set()               # the gate's runs unchanged


def test_full_fix_is_reported_next_to_shipped_full_v2_with_its_own_model():
    exp = {**EXP, "models": {**EXP["models"], "model_full_fix": "ff"}}
    kept, names = h3.CANDIDATE_REPORT["full_fix"]
    assert kept == "shipped full v2" and names[:2] == [h3.GATED["rtx"], "h3r_1080p_rtx_unpaced"]
    runs = {n: run(n) for n in names if n in h3.RUNS}
    for n in names[2:]:
        h3.RUNS[n] = h3.CANDIDATE_RUNS[n]          # run() reads h3.RUNS
        try:
            runs[n] = run(n, model={"folder": "model_full_fix", "channels": 48, "sha256": "ff",
                                    "rule": "fixed"})
        finally:
            del h3.RUNS[n]
    v = h3.candidate(runs, exp, "full_fix")
    assert v["complete"] and "gates" not in v and list(v["runs"]) == names
    assert v["runs"]["h3r_1080p_rtx_full_fix"]["passed"] is True
    runs["h3r_1080p_rtx_full_fix"]["model"]["sha256"] = "full"          # shipped v2 loaded instead
    v = h3.candidate(runs, exp, "full_fix")
    assert not v["complete"] and v["runs"]["h3r_1080p_rtx_full_fix"]["problems"] == ["model"]
    assert "model=model_full_fix&" in h3.url("h3r_1080p_rtx_full_fix")


def test_a_candidate_run_with_the_wrong_model_or_no_model_file_is_invalid():
    h3.RUNS["h3r_1080p_rtx_pilot_fix"] = h3.CANDIDATE_RUNS["h3r_1080p_rtx_pilot_fix"]
    try:
        r = run("h3r_1080p_rtx_pilot_fix", model={"sha256": "pilot", "rule": "fixed"})
    finally:
        del h3.RUNS["h3r_1080p_rtx_pilot_fix"]
    with_file = {**EXP, "models": {**EXP["models"], "model_pilot_fix": "pf"}}
    assert h3.check_run("h3r_1080p_rtx_pilot_fix", r, with_file) == ["model"]
    r["model"]["sha256"] = None
    assert "model" in h3.check_run("h3r_1080p_rtx_pilot_fix", r, EXP)
