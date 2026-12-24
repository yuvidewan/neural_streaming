"""The live sender end to end on the CPU (src/nvc/hybrid/live.py): x264 low-delay at a small
size and a small random integer model; the stream a player receives is checked frame by frame."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nvc.hybrid import fastint, live, sei

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid_fastint import small_tables  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
W, H = 96, 64


def write_source(path: Path, frames: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    y0 = rng.integers(0, 256, (H, W), dtype=np.uint8)
    c0 = rng.integers(64, 192, (H // 2, W // 2), dtype=np.uint8)
    with open(path, "wb") as f:
        for i in range(frames):
            f.write(np.roll(y0, (i, 2 * i), (0, 1)).tobytes())
            f.write(np.roll(c0, i, 1).tobytes())
            f.write(np.roll(c0, -i, 0).tobytes())


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("live")
    a, b = d / "a.yuv", d / "b.yuv"
    write_source(a, 30, 1)
    write_source(b, 30, 2)
    fast = fastint.FastInt(small_tables(0), "cpu")
    table = [min(max((qp - 20) // 2, 0), 14) for qp in range(52)]
    return d, [a, b], fast, table


def test_unpaced_stream_is_what_a_player_needs(setup):
    d, sources, fast, table = setup
    cfg = live.LiveConfig(sources, W, H, fps=30.0, frames=75, base="x264_lowdelay", value=30,
                          paced=False, ffmpeg=FFMPEG)
    rule = live.LevelRule(fast, table, "cpu")
    out = d / "out.264"
    res = live.run(cfg, rule, version=6, out_path=out)
    recs = res["records"]
    assert len(recs) == 75 and all(r["type"] in ("I", "P") for r in recs)
    stream = out.read_bytes()
    chk = live.check_stream(stream, W, H, FFMPEG)
    assert chk["access_units"] == 75 and chk["decoded_frames"] == 75
    assert chk["crc_mismatches"] == 0 and chk["messages"] == sum(1 for r in recs if r["side"])
    assert chk["levels"] == [r["level"] for r in recs]          # the player tracks every level
    idr = [r["i"] for r in recs if r["idr"]]     # the GOP's keyframes and x264's own scene cuts
    assert idr[0] == 0 and max(np.diff(idr + [75])) <= 30 and all(recs[i]["side"] for i in idr)
    # the rule again, offline, on what the player decodes: the same level on every frame, so
    # access units, decoded frames and source frames were paired correctly
    raw = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], input=stream,
                         capture_output=True, check=True).stdout
    src = live.FrameSource(sources, W, H)
    size = W * H * 3 // 2
    for r in recs:
        dec = live.split_planes(np.frombuffer(raw[r["i"] * size:(r["i"] + 1) * size], np.uint8), W, H)
        level, _ = rule(src.planes(r["i"]), dec, r["qp"])
        assert level == r["level"]
    s = res["summary"]
    assert s["frames"] == 75 and s["side_messages"] >= 3 and s["latency_max_s"] > 0


def test_paced_run_keeps_the_frame_clock(setup):
    d, sources, fast, table = setup
    cfg = live.LiveConfig(sources, W, H, fps=30.0, frames=45, base="x264_lowdelay", value=30,
                          paced=True, ffmpeg=FFMPEG)
    res = live.run(cfg, live.LevelRule(fast, table, "cpu"), version=6, out_path=d / "paced.264")
    ins = [r["in"] for r in res["records"]]
    assert np.allclose(np.diff(ins), 1 / 30, atol=1e-9)        # capture slots at the frame rate
    assert all(r["out"] >= r["in"] for r in res["records"])
    assert res["summary"]["paced"] and res["summary"]["frames"] == 45


def test_slice_info_reads_qp_from_a_prefix(setup):
    d, *_ = setup
    stream = (d / "out.264").read_bytes()
    from nvc.hybrid import h264
    full = h264.parse_stream(stream)
    sp = sei.AccessUnitSplitter()
    info = live.SliceInfo()
    got = [info(au) for au in sp.feed(stream) + sp.flush()]
    assert [g.qp for g in got] == [p.qp for p in full]
    assert [g.slice_type for g in got] == [p.slice_type for p in full]


def test_h6_verdict_bars_and_validity():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import hybrid_live as hl
    recs = [{"latency": 0.2, "level": 3} for _ in range(9000)]
    rep = {"model": "pilot", "records": recs,
           "summary": {"frames": 9000, "paced": True, "latency_p99_s": 0.2, "latency_median_s": 0.2,
                       "min_window_fps": 30.0, "throughput_fps": 30.0, "rule_ms_median": 10.0,
                       "rule_ms_p99": 12.0, "kbit_per_s": 6000, "side_messages": 400, "side_bytes": 12000},
           "player_check": {"decoded_frames": 9000, "crc_mismatches": 0, "levels_match": True}}
    load, alone = {"utilisation_mean": 75.0}, {"utilisation_mean": 50.0}
    assert hl.judge(rep, load, alone)["passed"]
    slow = dict(rep, records=recs[:-1] + [{"latency": 2.0, "level": 3}])
    assert hl.judge(slow, load, alone)["valid"] and not hl.judge(slow, load, alone)["passed"]
    assert not hl.judge(rep, load, {"utilisation_mean": 25.0})["valid"]        # not "half the GPU"
    assert not hl.judge(rep, None, alone)["valid"]
    bad = dict(rep, player_check={"decoded_frames": 9000, "crc_mismatches": 1, "levels_match": True})
    assert not hl.judge(bad, load, alone)["valid"]
    short = dict(rep, records=recs[:8000], summary=dict(rep["summary"], frames=8000),
                 player_check=dict(rep["player_check"], decoded_frames=8000))
    assert hl.judge(short, load, alone)["valid"] and not hl.judge(short, load, alone)["passed"]


def test_stream_with_the_webgpu_rule(setup):
    """The sender with the player's WebGPU filter (on the integrated GPU) and the pilot's own
    files and map: the stream a player receives is right on every frame."""
    pytest.importorskip("wgpu")
    from nvc.hybrid import sender, wgpu_filter as wf
    root = Path(__file__).resolve().parents[1]
    try:
        adapter = wf.pick_adapter("integrated")
    except RuntimeError:
        pytest.skip("no integrated GPU")
    d, sources, _, _ = setup
    gf = wf.GpuFilter(root / "web" / "hybrid" / "model", W, H, adapter=adapter)
    table = sender.load_map(root / "configs" / "hybrid_v2_map_pilot_x264_lowdelay.json")
    rule = live.GpuLevelRule(gf, table)
    cfg = live.LiveConfig(sources, W, H, fps=30.0, frames=60, base="x264_lowdelay", value=34,
                          paced=False, ffmpeg=FFMPEG)
    out = d / "gpu.264"
    recs = live.run(cfg, rule, version=6, out_path=out)["records"]
    stream = out.read_bytes()
    chk = live.check_stream(stream, W, H, FFMPEG)
    assert chk["decoded_frames"] == 60 and chk["crc_mismatches"] == 0
    assert chk["levels"] == [r["level"] for r in recs]
    raw = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], input=stream,
                         capture_output=True, check=True).stdout
    src = live.FrameSource(sources, W, H)
    size = W * H * 3 // 2
    for r in recs:
        dec = np.frombuffer(raw[r["i"] * size:(r["i"] + 1) * size], np.uint8)
        assert rule(src.flat(r["i"]), dec, r["qp"]) == (r["level"], r["tried"])


def test_stream_with_corrections(setup):
    """The sender that corrects the filter's last layer: what a player reads back, frame by frame, is
    what the sender decided, and the corrected picture is the one the sender scored."""
    pytest.importorskip("wgpu")
    import json

    from nvc.hybrid import correction as co, sender, wgpu_filter as wf
    root = Path(__file__).resolve().parents[1]
    try:
        adapter = wf.pick_adapter("integrated")
    except RuntimeError:
        pytest.skip("no integrated GPU")
    clip = Path("C:/hybrid_scratch/web/live_CityAlley_640x360.yuv")
    if not clip.is_file():
        pytest.skip("the clip is not on this machine")
    d, w, h = setup[0], 640, 360
    units = json.loads((root / "configs" / "hybrid_correction_light.json").read_text())["units"]
    gf = wf.GpuFilter(root / "web" / "hybrid" / "model_light", w, h, adapter=adapter, slots=4, corrections=True)
    rule = live.CorrectingRule(gf, sender.load_map(root / "configs" / "hybrid_v2_map_light_x264_lowdelay.json"), 2, units, 30.0)
    seen = {}
    scores_with = gf.scores_with

    def watch(src, dec, levels, tails):
        plain, extra = scores_with(src, dec, levels, tails)
        seen[len(seen)] = (levels, {t: x for t, x in zip(tails, extra)})
        return plain, extra
    gf.scores_with = watch
    cfg = live.LiveConfig([clip], w, h, fps=30.0, frames=90, base="x264_lowdelay", value=30, paced=False,
                          extra_encoder_args=["-g", "30"], ffmpeg=FFMPEG)
    out, at = d / "corrected.264", []
    recs = live.run(cfg, rule, version=2, out_path=out, on_frame=lambda r: at.append(rule.at))["records"]
    stream = out.read_bytes()
    chk = live.check_stream(stream, w, h, FFMPEG)
    assert chk["decoded_frames"] == 90 and chk["crc_mismatches"] == 0 and chk["unknown_corrections"] == 0
    assert chk["levels"] == [r["level"] for r in recs] and chk["corrections"] == [r["correction"] for r in recs]
    assert sum(c is not None for c in chk["corrections"]) > 45 and len(rule.rules.sent_bytes) >= 2
    assert gf.pending                                            # the last frame's sums, not yet used:
    live.CorrectingRule(gf, rule.table, 2, units, 30.0)          # the next stream must not begin with them
    assert not gf.pending
    # the reference filter with the correction read back from the stream gives the errors the sender saw
    aus = sei.AccessUnitSplitter()
    tracker, raw = sei.Tracker(), subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        input=stream, capture_output=True, check=True).stdout
    size, src, checked = w * h * 3 // 2, live.FrameSource([clip], w, h), 0
    for i, au in enumerate(aus.feed(stream) + aus.flush()):
        now = tracker.next(sei.read_side(au), sei.is_idr(au))
        if not now.data or i % 17:
            continue
        q, step = co.decode(now.data, gf.features)
        gf.load_tail(0, co.fold(gf.tail, q, step, np.asarray(units)))
        dec = np.frombuffer(raw[i * size:(i + 1) * size], np.uint8)
        _, (mine,) = scores_with(src.flat(i), dec, [now.level], (0,))
        levels, extra = seen[i]
        assert np.array_equal(mine[0], extra[at[i]][levels.index(now.level)]), i
        checked += 1
    assert checked >= 2
