"""The program of the final test (scripts/final_test.py, scripts/final_report.py) on small generated clips, on the
processor. None of the test's own videos is opened here."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
import final_report as fr  # noqa: E402
import final_test as ft  # noqa: E402
from test_hybrid_fastint import small_tables  # noqa: E402

from nvc.hybrid import h264, sei  # noqa: E402
from nvc.hybrid.rebuilt import RebuiltPostProcessor  # noqa: E402
from nvc.hybrid.splitfilter import SplitFilter  # noqa: E402

fair = ft.fair
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")


def has_vmaf() -> bool:
    return shutil.which("ffmpeg") is not None and "libvmaf" in ft.subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout


class SmallTools(ft.Tools):
    """Small made-up filters in place of the shipped ones, which are not on every machine."""

    def filter(self, clip, height):
        name = ft.hl.shipped_model(clip.content, height)
        if name not in self.filters:
            tables = small_tables(3)
            self.filters[name] = (SplitFilter(tables, self.dev), np.full(tables["config"]["channels"] + 1, 64))
        return name, *self.filters[name]


@pytest.fixture
def clip(tmp_path):
    c = ft.Clip("xiph", "phone", "screen", 118, 220, "30000/1001", 10, ((tmp_path / "phone.y4m", 10),))
    ft.write_y4m(c, 1)
    return c


@pytest.fixture
def tools(tmp_path):
    torch.manual_seed(0)
    paths = {}
    for size in ("full", "half"):
        paths[size] = tmp_path / f"{size}.pt"
        torch.save({"model": RebuiltPostProcessor().state_dict()}, paths[size])
    return SmallTools("cpu", paths)


@pytest.fixture(autouse=True)
def own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "folder", lambda suite: tmp_path / "runs" / suite)
    monkeypatch.setattr(ft, "WORK", tmp_path / "work")


# ---------------------------------------------------------------------------- the list of jobs


def test_the_final_list_is_the_approved_plan():
    jobs = ft.jobs("final")
    clips = {c.group: 0 for c in (j.clip for j in jobs)}
    for c in {(j.clip.group, j.clip.name) for j in jobs}:
        clips[c[0]] += 1
    assert clips == {"uvg": 7, "mcljcv": 30, "xiph": 17, "films": 4, "screen": 7, "generated": 4, "games": 10, "cuts": 3, "long": 2}
    assert len({j.id for j in jobs}) == len(jobs)
    count = {}
    for j in jobs:
        count.setdefault((j.kind, j.size and j.size[1], j.base), []).append(j.values)
    wide, narrow = tuple(range(8, 47, 2)), tuple(range(20, 45, 2))
    for base in ("x264_lowdelay", "x264_default"):
        assert sorted(count["filter", None, base]) == sorted([wide] * 79 + [narrow] * 5)
        for height in (720, 480, 360):
            assert count["filter", height, base] == [narrow] * 17
    for base in ("x264_veryfast_lowdelay", "nvenc_lowlatency", "qsv_lowdelay", "x264_default_visual"):
        assert count["filter", None, base] == [narrow] * 79
    for base in ("x265_lowdelay", "x265_default"):
        assert count["reference", None, base] == [wide] * 79
    assert count["sizes", None, "x264_lowdelay"] == [wide] * 79 and count["cbr", None, "nvenc_cbr"] == [(3000, 4500, 6000, 8000)] * 79
    assert all(j.rebuilt == (j.kind == "filter" and j.base == "x264_lowdelay" and not j.size and j.clip.group not in ("cuts", "long")) for j in jobs)


def test_the_filters_are_the_frozen_ones():
    frozen = ft.e.read_json(ROOT / "configs" / "hybrid_frozen.json")["filters"]
    pick = ft.hl.shipped_model
    assert pick("camera", 1080) == frozen["camera above 720 lines"]
    assert pick("screen", 1080) == pick("animation", 1080) == pick("screen", 2220) == frozen["screen and animation above 720 lines"]
    assert {pick(c, 720) for c in ("camera", "screen", "animation")} == {frozen["720 lines or less"]}


def test_points_are_added_only_where_the_curve_ends_inside_the_band(clip):
    job = ft.Job("filter", "x264_lowdelay", clip, (20, 22), band=(0.1, 1.0))

    def points(*bpps):
        return [{"value": v, "plain": {"bpp": b}, "ours": {"bpp": b * 1.01}} for v, b in bpps]
    assert ft.pending(job, []) == [20, 22] and ft.pending(job, points((20, 0.5))) == [22]
    assert ft.pending(job, points((20, 1.2), (22, 0.09))) == []
    assert ft.pending(job, points((20, 0.9), (22, 0.5))) == [18, 24]
    assert ft.pending(job, points((20, 1.2), (22, 0.0995))) == [24]            # with the messages it is above 0.1
    assert ft.pending(job, points((20, 1.2), (2, 0.9), (51, 0.5), (22, 0.6))) == []      # no more values left at either end
    assert ft.pending(ft.Job("cbr", "nvenc_cbr", clip, (3000,)), points((3000, 0.5))) == []


# ---------------------------------------------------------------------------- sizes and files


def test_sizes():
    assert [ft.small_size((1920, 1080), n) for n in ft.SIZES] == [(1280, 720), (960, 540), (480, 270)]
    assert [ft.small_size((1078, 2220), n) for n in ft.SIZES] == [(718, 1480), (540, 1110), (270, 556)]
    raw = np.random.default_rng(0).integers(0, 256, 2 * 118 * 220 * 3 // 2, dtype=np.uint8)
    wide = ft.fitted(raw, (118, 220), (120, 220))
    y, u, _ = fair.split_planes(wide, 120, 220)
    assert (y[:, :, 118] == y[:, :, 117]).all() and (u[:, :, 59] == u[:, :, 58]).all()
    assert np.array_equal(ft.fitted(wide, (120, 220), (118, 220)), raw)


def test_reading_clips(clip, tmp_path):
    raw, one = clip.read(), 118 * 220 * 3 // 2
    assert raw.size == 10 * one and np.array_equal(raw, np.frombuffer(b"".join(ft.draw(118, 220, 10, 1)), np.uint8))
    path = clip.parts[0][0]
    cut = ft.Clip("cuts", "x", "camera", 118, 220, clip.rate, 5, ((path, 3), (path, 2)))
    assert np.array_equal(cut.read(), np.concatenate([raw[:3 * one], raw[:2 * one]]))
    raw.tofile(tmp_path / "a.yuv")
    assert np.array_equal(ft.Clip("g", "a", "screen", 118, 220, "15", 10, ((tmp_path / "a.yuv", 10),)).read(), raw)
    for wrong in ({"rate": "30"}, {"height": 222}, {"frames": 11, "parts": ((path, 11),)}, {"frames": 9}):
        with pytest.raises(ValueError):
            ft.Clip(**{**vars(clip), **wrong}).read()


# ---------------------------------------------------------------------------- the jobs themselves


@needs_ffmpeg
def test_filter_job(clip, tools):
    job = ft.Job("filter", "x264_lowdelay", clip, (24, 40), rebuilt=True)
    data = ft.run_job("t", job, tools)
    assert [p["value"] for p in data["points"]] == [24, 40]
    raw, v, pixels = clip.read(), clip.video(), 118 * 220 * 10
    for p in data["points"]:
        stream = ft.encode(raw, v, clip.rate, fair.ARMS["x264_lowdelay"], p["value"])
        decoded = ft.decode(stream, "h264", v)
        direct = fair.score_yuv(raw, decoded, 118, 220)
        assert p["stream_sha256"] == ft.sha(stream) and p["decoded_sha256"] == ft.sha(decoded) and p["bytes"] == len(stream)
        assert all(abs(p["plain"][k] - direct[k]) < 1e-9 for k in ("psnr_y", "psnr_u", "psnr_v", "psnr_yuv"))
        assert p["plain"]["bpp"] == len(stream) * 8 / pixels and p["ours"]["bpp"] == (len(stream) + p["ours"]["side_bytes"]) * 8 / pixels
        assert sum(p["frame_bytes"]) == len(stream) or abs(sum(p["frame_bytes"]) - len(stream)) <= 40       # start codes may be 3 bytes long
        assert p["rebuilt"]["bpp"] == p["plain"]["bpp"] and abs(p["rebuilt"]["psnr_yuv"] - p["plain"]["psnr_yuv"]) < 0.2
    assert ft.pending(job, data["points"]) == [] and ft.load("t", job)["points"] == ft.e.read_json(ft.job_path("t", job))["points"]


@needs_ffmpeg
def test_the_corrected_numbers_do_not_need_the_other_arms_and_match_the_pictures(clip, tools):
    raw, v = clip.read(), clip.video()
    src, stream = fair.split_planes(raw, 118, 220), ft.encode(raw, v, clip.rate, fair.ARMS["x264_default"], 34)
    pt = ft.hs.Coded(34, stream, ft.decode(stream, "h264", v), v)
    name, sf, units = tools.filter(clip, 220)
    table, seen = ft.hs.map_for(name, "x264_default"), []

    def keep(flat):
        seen.append(flat.copy())
        return {"more": 1}
    whole = ft.hs.score_point(sf, 11, table, units, v, src, pt, False)
    alone = ft.hs.score_point(sf, 11, table, units, v, src, pt, False, measure=keep, only_corrected=True)
    assert whole["corrected"] == {k: x for k, x in alone["corrected"].items() if k != "more"} and alone["corrected"]["more"] == 1
    assert whole["messages"] == alone["messages"] and whole["off"] == alone["off"] and "today" in whole and "today" not in alone
    direct = fair.score_yuv(raw, seen[0].ravel(), 118, 220)
    assert abs(direct["psnr_yuv"] - alone["corrected"]["psnr_yuv"]) < 1e-9


@needs_ffmpeg
def test_sizes_job(clip, tools):
    job = ft.Job("sizes", "x264_lowdelay", clip, (24, 36))
    data = ft.run_job("t", job, tools)
    assert [(p["size"], p["value"]) for p in data["points"]] == [(s, v) for s in sorted(ft.SIZES) for v in (24, 36)]
    raw, v = clip.read(), clip.video()
    for p in data["points"]:
        assert tuple(p["coded_size"]) == ft.small_size((118, 220), p["size"]) and ("rebuilt" in p) == (p["size"] == "1/2")
        assert p["plain"]["bpp"] == p["bytes"] * 8 / v.luma_pixels and p["ours"]["bpp"] == (p["bytes"] + p["ours"]["side_bytes"]) * 8 / v.luma_pixels
    p = next(p for p in data["points"] if (p["size"], p["value"]) == ("1/2", 24))
    sv = clip.video((60, 110))
    small = ft.scaled(ft.fitted(raw, (118, 220), (120, 220)), (120, 220), (60, 110))
    stream = ft.encode(small, sv, clip.rate, fair.ARMS["x264_lowdelay"], 24)
    back = ft.fitted(ft.scaled(ft.decode(stream, "h264", sv), (60, 110), (120, 220)), (120, 220), (118, 220))
    assert p["stream_sha256"] == ft.sha(stream) and abs(p["plain"]["psnr_yuv"] - fair.score_yuv(raw, back, 118, 220)["psnr_yuv"]) < 1e-9


@needs_ffmpeg
def test_reference_ladder_and_a_stop_in_the_middle(clip, tools):
    job = ft.Job("reference", "x265_lowdelay", clip, (30, 40))
    data = ft.run_job("t", job, tools)
    raw, v = clip.read(), clip.video()
    stream = ft.encode(raw, v, clip.rate, fair.ARMS["x265_lowdelay"], 30)
    direct = fair.score_yuv(raw, ft.decode(stream, "hevc", v), 118, 220)
    assert data["points"][0]["bytes"] == len(stream) and abs(data["points"][0]["plain"]["psnr_yuv"] - direct["psnr_yuv"]) < 1e-9

    small = ft.Job("filter", "x264_default", clip, (24, 32, 40), (80, 148))
    whole = ft.run_job("whole", small, tools)
    steps = ft.do_filter(small, tools, [])
    first = next(steps)
    steps.close()
    ft.e.write_json(ft.job_path("part", small), ft.load("part", small) | {"points": [first]})
    assert ft.run_job("part", small, tools)["points"] == whole["points"] and whole["size"] == [80, 148]
    assert "filter_148p/" in small.id


@pytest.mark.skipif(not has_vmaf(), reason="needs FFmpeg with libvmaf")
def test_viewer_scores(tmp_path, tools):
    c = ft.Clip("films", "film", "animation", 240, 208, "24", 8, ((tmp_path / "f.y4m", 8),))
    ft.write_y4m(c, 2)
    p = ft.run_job("t", ft.Job("filter", ft.VISUAL, c, (36,)), tools)["points"][0]
    raw, v = c.read(), c.video()
    raw.tofile(tmp_path / "f.yuv")
    decoded = ft.decode(ft.encode(raw, v, "24", fair.ARMS[ft.VISUAL], 36), "h264", v)
    assert abs(p["plain"]["vmaf_neg"] - ft.e.vmaf_neg(tmp_path / "f.yuv", decoded, v)) < 1e-4
    same = ft.viewer_scores(tmp_path / "f.yuv", raw, v)
    assert same["ms_ssim"] > 0.9999 and same["vmaf"] > p["plain"]["vmaf"] and set(same) <= set(p["ours"])
    assert not list((tmp_path / "work").iterdir())


@needs_ffmpeg
def test_messages_lie_in_the_stream_as_counted(clip, tools):
    raw, v = clip.read(), clip.video()
    stream = ft.encode(raw, v, clip.rate, fair.ARMS["x264_lowdelay"], 36)
    r = tools.score(clip, "x264_lowdelay", v, fair.split_planes(raw, 118, 220), ft.hs.Coded(36, stream, ft.decode(stream, "h264", v), v))
    splitter = sei.AccessUnitSplitter()
    units = [*splitter.feed(stream), *splitter.flush()]
    sent = b"".join(au if m is None else sei.insert(au, m) for au, m in zip(units, r["messages"], strict=True))
    assert sum(len(m) for m in r["messages"] if m) == r["corrected"]["side_bytes"] == len(sent) - len(b"".join(units))
    assert np.array_equal(ft.decode(sent, "h264", v), ft.decode(stream, "h264", v))


def test_failed_jobs_do_not_end_the_night_and_the_report_stays_closed(clip, tools, monkeypatch, capsys):
    jobs = [ft.Job("reference", "x265_lowdelay", ft.Clip(**{**vars(clip), "name": n}), (30,)) for n in ("a", "b")]
    monkeypatch.setattr(ft, "jobs", lambda suite: jobs)
    monkeypatch.setattr(ft, "Tools", lambda device: tools)

    def work(job, _tools, points):
        if job.clip.name == "a":
            raise RuntimeError("broken")
        yield {"value": 30, "plain": {"bpp": 1.0, "psnr_yuv": 44.123}}
    monkeypatch.setitem(ft.DO, "reference", work)
    args = ft.argparse.Namespace(suite="trial", only=None, values=None, device="cpu", give_up=20)
    assert ft.cmd_run(args) == 1
    said = capsys.readouterr().out
    assert "FAILED reference/x265_lowdelay/xiph_a: RuntimeError: broken" in said and "NOT COMPLETE" in said and "44.1" not in said and "dB" not in said
    with pytest.raises(SystemExit, match="1 of 2 jobs are not finished"):
        ft.cmd_report(args)


def test_the_final_run_needs_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "LOCK", tmp_path / "none.json")
    args = ft.argparse.Namespace(suite="final", only=None, values=None, device="cuda", give_up=20)
    with pytest.raises(SystemExit, match="is missing"):
        ft.cmd_run(args)
    args.values = "32"
    with pytest.raises(SystemExit, match="no options"):
        ft.cmd_run(args)
    a = {"code": {"x": "1", "y": "2"}, "jobs": "k"}
    assert ft.differences(a, a) == [] and ft.differences(a, {"code": {"x": "1", "y": "3"}, "jobs": "l"}) == ["code: y", "jobs"]


# ---------------------------------------------------------------------------- the tables


def fake(kind, base, group, name, values, share, size=None, frames=96, extra=()):
    """A job whose tested curve needs `share` of the anchor's bits at the same quality."""
    points = []
    for v in values:
        level = v if v < 100 else 40 - v / 400                  # a bitrate in kbit/s: more is better
        bpp, q = 2.0 ** ((26 - level) / 5), 50 - 0.45 * level
        p = {"value": v, "bytes": 1000, "frame_bytes": [10] * frames, "plain": {"bpp": bpp, "psnr_yuv": q, "frame_psnr": [q] * frames},
             "ours": {"bpp": bpp * share, "psnr_yuv": q, "side_bytes": 5, "frame_psnr": [q + 0.1] * frames}, "rebuilt": {"bpp": bpp * 0.97, "psnr_yuv": q}}
        for side in ("plain", "ours"):
            p[side] |= {"vmaf_neg": q, "vmaf": q, "ms_ssim_db": q / 3}
        points.append(p | dict(extra))
    small = f"_{size[1]}p" if size else ""
    return f"{kind}{small}/{base}/{group}_{name}", {"clip": [group, name], "size": size or [1920, 1080], "band": (0.016, 0.129), "points": points}


def test_tables_give_back_what_was_put_in():
    wide, narrow, jobs = range(2, 51, 2), range(20, 45, 2), {}
    shares = {("uvg", "A"): 0.9, ("mcljcv", "videoSRC01"): 0.8, ("xiph", "dinner"): 1.05, ("films", "sintel_trailer"): 0.7, ("games", "G"): 0.95}
    for (g, n), s in shares.items():
        for base in fr.HEADLINE:
            jobs |= [fake("filter", base, g, n, wide, s)]
        for base in (*fr.REPORTED, fr.VISUAL):
            jobs |= [fake("filter", base, g, n, narrow, s)]
        for base in fr.REFERENCES:
            jobs |= [fake("reference", base, g, n, wide, 1)]
        key, d = fake("sizes", "x264_lowdelay", g, n, range(8, 47, 2), s)
        d["points"] = [p | {"size": z, "plain": p["plain"] | {"bpp": p["plain"]["bpp"] * k}, "ours": p["ours"] | {"bpp": p["ours"]["bpp"] * k}} for p in d["points"] for z, k in (("2/3", 2.0), ("1/2", 0.5), ("1/4", 3.0))]
        jobs[key] = d
        jobs |= [fake("cbr", "nvenc_cbr", g, n, (3000, 4500, 6000, 8000), s, extra={"seconds_of_video": 1.0, "target_kbits": 8}.items())]
    for base in fr.HEADLINE:
        jobs |= [fake("filter", base, "cuts", "A_B", narrow, 0.9), fake("filter", base, "long", "A", narrow, 0.9)]
        for size in ((1280, 720), (854, 480), (640, 360)):
            jobs |= [fake("filter", base, "uvg", "A", narrow, 0.9, size)]
    t = fr.tables(jobs)
    for part in ("whole", "band", "middle"):
        rows = t["with the filter against the same encoder"]["x264_lowdelay"][part]
        assert {k: round(v, 6) for k, v in rows["every clip"]["per_clip"].items()} == {f"{g}/{n}": round(100 * s - 100, 6) for (g, n), s in shares.items()}
        assert rows["every clip"]["wins"] == 4 and rows["every clip"]["losses"] == ["xiph/dinner"] and rows["every clip"]["worst_clip"] == "xiph/dinner"
        assert rows["camera"]["clips"] == 3 and rows["camera without dinner, factory, life"]["clips"] == 2 and "animation without sintel_trailer" not in rows
    assert not t["R1"]["passed"] and t["R1"]["rows"]["x264_lowdelay, whole"]["losses"] == ["xiph/dinner"]
    assert round(t["viewer scores"]["VMAF NEG"]["whole"]["animation"]["mean"], 6) == -30
    assert round(t["against another encoder"]["filter on x264_lowdelay against x265_default"]["whole"]["UVG"]["mean"], 6) == -10
    switched = t["size switching"]
    assert round(switched["our filter alone against B2"]["band"]["UVG"]["mean"], 0) > 50 and switched["B1 against plain x264"]["whole"]["UVG"]["mean"] < -45
    assert abs(switched["ours against plain x264"]["whole"]["UVG"]["mean"] + 10) < 1e-6
    assert round(switched["rebuilt network at full size, no switching"]["whole"]["UVG"]["mean"], 6) == -3
    assert set(t["streaming ladder"]) == {f"{r} {b}" for r in ("1080p", "720p", "480p", "360p") for b in fr.HEADLINE}
    assert t["constant bitrate"]["bitrate_error_percent"]["points"] == 20 and abs(t["constant bitrate"]["bitrate_error_percent"]["mean"] - 0.5) < 1e-9
    assert abs(t["scene cuts and long clips"]["x264_default"]["cuts/A_B"]["after the cut"]["gain_db_after_the_cut"] - 0.1) < 1e-9
    text = fr.text(t, "x")
    assert "R1" in text and "NOT MET" in text and "loses on xiph/dinner" in text


def test_interval_and_frontier():
    s = fr.stats({f"a/{i}": float(x) for i, x in enumerate(np.linspace(-10, -2, 30))})
    assert s["interval"][0] < s["mean"] < s["interval"][1] and s["interval"] == fr.stats(s["per_clip"])["interval"] and s["wins"] == 30
    points = [(1, 30), (2, 29), (2, 31), (3, 31), (3, 32), (1, 28)]
    assert fr.frontier(points) == [(1, 30), (2, 31), (3, 32)]
    assert fr.in_band([(0.01, 30), (0.2, 40)], [(0.01, 30), (0.2, 30.5)]) is None


def test_the_stream_reader_finds_every_start_code():
    assert h264.start_codes(b"\0\0\1a\0\0\0\1b\0\0\1") == [3, 8, 12] and h264.nal_units(b"\0\0\1a\0\0\0\1b") == [b"a", b"b"]
