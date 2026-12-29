"""The tables of the final test (docs/PLAN_hybrid.md, amendment 1c part 2), from the finished jobs of
scripts/final_test.py. Nothing here touches a video: points in, tables out.

Every number is a BD-rate in percent (negative: fewer bits for the same quality), per clip, then the mean, median,
worst clip, wins and a 95% interval of the mean from 10,000 bootstrap draws over the group's clips (seed 0).
Ranges: `whole` the planned points (CRF 8 to 46, or 20 to 44 where only those were coded), `band` the quality between
1 and 8 Mbit/s at 1080p30 on the tested curve (all points, the added ones too), `middle` CRF 20 to 44 as in gates H4 and S4.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nvc.evaluation import fair  # noqa: E402

HEADLINE = ("x264_lowdelay", "x264_default")
REPORTED = ("x264_veryfast_lowdelay", "nvenc_lowlatency", "qsv_lowdelay")
REFERENCES = ("x265_lowdelay", "x265_default")
VISUAL = "x264_default_visual"
METRICS = {"vmaf_neg": "VMAF NEG", "vmaf": "VMAF", "ms_ssim_db": "MS-SSIM (luma)"}
PLANNED, MIDDLE = range(8, 47), range(20, 45)
RUNG_BANDS = {"1080p": (3.0, 8.0), "720p": (1.5, 4.0), "480p": (0.8, 1.5), "360p": (0.4, 0.8)}      # Mbit/s at 30 frames/s
CAMERA = ("uvg", "mcljcv", "xiph")
GREETINGS = ("dinner", "factory", "life")                       # may be computer-made pictures
TITLES = ("sintel_trailer",)                                    # about half its frames are a title or black
DRAWS, SEED = 10_000, 0
NAMES = {"uvg": "UVG", "mcljcv": "MCL-JCV", "xiph": "Xiph camera", "films": "animation", "screen": "real screen", "generated": "generated screen", "games": "games"}

Per = dict[str, "float | None"]                                 # "group/clip" -> BD-rate


def curve(points: list[dict], side: str, values=None, metric: str = "psnr_yuv") -> list[tuple[float, float]]:
    return sorted((p[side]["bpp"], p[side][metric]) for p in points if values is None or p["value"] in values)


def frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The best points of several curves together: none is at least as good with no more bits."""
    out: list[tuple[float, float]] = []
    for rate, q in sorted(points, key=lambda x: (x[0], -x[1])):
        if not out or q > out[-1][1]:
            out.append((rate, q))
    return out


def band_of(test, low: float, high: float):
    """The quality between two rates on the tested curve, clipped to its points; None if narrower than 1 dB."""
    return fair.streaming_band(test, (low, high))


def rate(anchor, test, band=None) -> float | None:
    return fair.bd_rate_pchip(anchor, test, band)["bd_rate"]


def in_band(anchor, test, limits=fair.STREAMING_BAND_BPP) -> float | None:
    band = band_of(test, *limits)
    return None if band is None else rate(anchor, test, band)


def stats(per: Per) -> dict:
    scored = {k: x for k, x in per.items() if x is not None}
    out = {"clips": len(per), "scored": len(scored), "not_scored": sorted(set(per) - set(scored)), "per_clip": per}
    if scored:
        x = np.array(list(scored.values()))
        draws = x[np.random.default_rng(SEED).integers(0, len(x), (DRAWS, len(x)))].mean(1)
        worst = max(scored, key=scored.get)
        out |= {"mean": float(x.mean()), "median": float(np.median(x)), "worst": scored[worst], "worst_clip": worst, "best": float(x.min()),
                "wins": int((x < 0).sum()), "robust_wins": int((x <= fair.ROBUST_WIN).sum()), "losses": sorted(k for k, v in scored.items() if v >= 0),
                "interval": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
    return out


def groups(per: Per) -> dict[str, dict]:
    """One row per group of the plan, and every clip together."""
    def part(keep) -> Per:
        return {k: x for k, x in per.items() if keep(*k.split("/", 1))}
    rows = {"every clip": per, "camera": part(lambda g, n: g in CAMERA), **{NAMES[g]: part(lambda k, n, g=g: k == g) for g in NAMES}}
    if any(n.split("/")[1] in GREETINGS for n in per):
        rows["camera without dinner, factory, life"] = part(lambda g, n: g in CAMERA and n not in GREETINGS)
    if any(n.split("/")[1] in TITLES for n in per):
        rows["animation without sintel_trailer"] = part(lambda g, n: g == "films" and n not in TITLES)
    if not any(k.split("/")[0] in NAMES for k in per):          # the suites for trying: their own groups
        rows |= {g: part(lambda k, n, g=g: k == g) for g in sorted({k.split("/")[0] for k in per})}
    return {n: stats(p) for n, p in rows.items() if p}


class Data:
    """The finished jobs by kind: `points(kind, base)` gives clip -> points."""

    def __init__(self, jobs: dict[str, dict]) -> None:
        self.jobs: dict[tuple[str, str], dict[str, dict]] = {}
        for key, d in jobs.items():
            kind, base, _ = key.split("/", 2)
            self.jobs.setdefault((kind, base), {})["/".join(d["clip"])] = d

    def points(self, kind: str, base: str, test: bool = True) -> dict[str, list[dict]]:
        """Clip -> points; the scene cuts and the long clips are not part of the test set and come on their own."""
        return {c: d["points"] for c, d in self.jobs.get((kind, base), {}).items() if (c.split("/")[0] not in ("cuts", "long")) == test}

    def job(self, kind: str, base: str, clip: str) -> dict:
        return self.jobs[(kind, base)][clip]


def ranges(anchor: dict[str, list[dict]], test: dict[str, list[dict]], sides: tuple[str, str], wide: bool) -> dict[str, dict]:
    """`sides`: which curve of each job's points, the anchor's and the tested one's."""
    a, t = sides
    out = {"whole": groups({c: rate(curve(anchor[c], a, PLANNED if wide else MIDDLE), curve(test[c], t, PLANNED if wide else MIDDLE)) for c in test}),
           "band": groups({c: in_band(curve(anchor[c], a), curve(test[c], t)) for c in test})}
    return out | ({"middle": groups({c: rate(curve(anchor[c], a, MIDDLE), curve(test[c], t, MIDDLE)) for c in test})} if wide else {})


def switching(full: dict[str, list[dict]], sizes: dict[str, list[dict]]) -> dict[str, dict]:
    """B1, B2, B3 and our filter alone, all against plain x264 low-delay at full size, and against each other."""
    def curves(c: str, points: list[dict]) -> dict[str, list]:
        small = sizes[c]
        half = [p for p in small if p["size"] == "1/2"]
        return {"plain": curve(points, "plain"), "ours": curve(points, "ours"), "B1": frontier([*curve(points, "plain"), *curve(small, "plain")]),
                "B2": frontier([*curve(points, "plain"), *curve(half, "plain"), *curve(points, "rebuilt"), *curve(half, "rebuilt")]),
                "B3": frontier([*curve(points, "ours"), *curve(small, "ours")])}
    planned = {c: curves(c, [p for p in full[c] if p["value"] in PLANNED]) for c in sizes}
    every = {c: curves(c, full[c]) for c in sizes}
    pairs = {f"{n} against plain x264": ("plain", n) for n in ("B1", "B2", "B3", "ours")} | \
            {"our filter alone against B2": ("B2", "ours"), "B3 against B1": ("B1", "B3"), "B3 against B2": ("B2", "B3")}
    out = {name: {"whole": groups({c: rate(planned[c][a], planned[c][t]) for c in sizes}), "band": groups({c: in_band(every[c][a], every[c][t]) for c in sizes})}
           for name, (a, t) in pairs.items()}
    network = {c: rate(curve(full[c], "plain", PLANNED), curve(full[c], "rebuilt", PLANNED)) for c in sizes}
    return out | {"rebuilt network at full size, no switching": {"whole": groups(network)}}


def ladder(data: Data) -> dict[str, dict]:
    out = {}
    clips = set(data.points("filter_720p", HEADLINE[0]))
    for rung, (low, high) in RUNG_BANDS.items():
        for base in HEADLINE:
            kind = "filter" if rung == "1080p" else f"filter_{rung}"
            per, whole = {}, {}
            for c, points in data.points(kind, base).items():
                if c not in clips:
                    continue
                w, h = data.job(kind, base, c)["size"]
                limits = (low * 1e6 / 30 / (w * h), high * 1e6 / 30 / (w * h))
                per[c] = in_band(curve(points, "plain"), curve(points, "ours"), limits)
                whole[c] = rate(curve(points, "plain", MIDDLE), curve(points, "ours", MIDDLE))
            out[f"{rung} {base}"] = {"band": {"the 17 clips": stats(per)}, "whole": {"the 17 clips": stats(whole)}}
    return {k: v for k, v in out.items() if v["band"]["the 17 clips"]["clips"]}


def constant_bitrate(data: Data) -> dict:
    points = data.points("cbr", "nvenc_cbr")
    error = {f"{c} {p['value']}": 100 * ((p["bytes"] + p["ours"]["side_bytes"]) * 8 / p["seconds_of_video"] / 1000 / p["target_kbits"] - 1) for c, ps in points.items() for p in ps}
    share = [p["ours"]["side_bytes"] / p["bytes"] * 100 for ps in points.values() for p in ps]
    gain = {c: float(np.mean([p["ours"]["psnr_yuv"] - p["plain"]["psnr_yuv"] for p in ps])) for c, ps in points.items()}
    x = np.array(list(error.values()))
    return {"rate": groups({c: rate(curve(ps, "plain"), curve(ps, "ours")) for c, ps in points.items()}),
            "bitrate_error_percent": {"mean": float(x.mean()), "mean_size": float(np.abs(x).mean()), "highest": float(x.max()), "lowest": float(x.min()), "over_5_percent": int((x > 5).sum()), "points": len(x), "per_point": error},
            "side_messages_percent": {"mean": float(np.mean(share)), "highest": float(np.max(share))}, "gain_db": gain, "gain_db_mean": float(np.mean(list(gain.values())))}


def after_the_cut(points: list[dict], cut: int = 48, count: int = 5, value: int = 32) -> dict | None:
    """The five frames after the cut at CRF 32: their share of the bits, and what the filter gains there and elsewhere."""
    p = next((p for p in points if p["value"] == value), None)
    if p is None or len(p["frame_bytes"]) < cut + count:
        return None
    gain = np.array(p["ours"]["frame_psnr"]) - np.array(p["plain"]["frame_psnr"])
    there = np.zeros(len(gain), bool)
    there[cut:cut + count] = True
    return {"bits_percent": 100 * sum(p["frame_bytes"][cut:cut + count]) / sum(p["frame_bytes"]), "psnr": float(np.mean(p["plain"]["frame_psnr"][cut:cut + count])),
            "gain_db_after_the_cut": float(gain[there].mean()), "gain_db_elsewhere": float(gain[~there].mean())}


def flags(data: Data) -> dict[str, list[str]]:
    """Clips whose numbers need a second look: the two BD-rate methods differ by more than 3 points, a curve that is
    not monotone, or points that end inside the streaming band."""
    out: dict[str, list[str]] = {"methods differ": [], "not monotone": [], "ends inside the band": []}
    for (kind, base), jobs in data.jobs.items():
        if not kind.startswith("filter"):
            continue
        for c, d in jobs.items():
            a, t = curve(d["points"], "plain"), curve(d["points"], "ours")
            r, name = fair.compare(a, t), f"{kind} {base} {c}"
            low, high = d["band"] or (0, float("inf"))
            for hit, key in ((r["method_gap_flag"], "methods differ"), (not r["monotone"], "not monotone"), (d["band"] and (t[0][0] > low or a[-1][0] < high), "ends inside the band")):
                if hit:
                    out[key].append(name)
    return out


def tables(jobs: dict[str, dict]) -> dict:
    data = Data(jobs)
    out: dict = {"with the filter against the same encoder": {}, "viewer scores": {}, "against another encoder": {}}
    for base in (*HEADLINE, *REPORTED):
        if points := data.points("filter", base):
            out["with the filter against the same encoder"][base] = ranges(points, points, ("plain", "ours"), base in HEADLINE)
    if points := data.points("filter", VISUAL):
        for metric, name in METRICS.items():
            out["viewer scores"][name] = {"whole": groups({c: rate(curve(p, "plain", MIDDLE, metric), curve(p, "ours", MIDDLE, metric)) for c, p in points.items()})}
    plain = {b: data.points("filter", b) for b in HEADLINE} | {b: data.points("reference", b) for b in REFERENCES}
    for test, anchor in ((HEADLINE[0], HEADLINE[1]), *((h, r) for h in HEADLINE for r in REFERENCES)):
        if plain[test] and plain[anchor]:
            two = ranges(plain[anchor], plain[test], ("plain", "ours"), True)
            two.pop("middle")
            out["against another encoder"][f"filter on {test} against {anchor}"] = two
    if sizes := data.points("sizes", HEADLINE[0]):
        out["size switching"] = switching(plain[HEADLINE[0]], sizes)
    if small := ladder(data):
        out["streaming ladder"] = small
    if data.points("cbr", "nvenc_cbr"):
        out["constant bitrate"] = constant_bitrate(data)
    extra = {b: data.points("filter", b, test=False) for b in HEADLINE}
    out["scene cuts and long clips"] = {b: {c: {"whole": rate(curve(p, "plain", MIDDLE), curve(p, "ours", MIDDLE)), "band": in_band(curve(p, "plain"), curve(p, "ours")),
                                                **({"after the cut": after_the_cut(p)} if c.startswith("cuts/") else {})} for c, p in ps.items()} for b, ps in extra.items() if ps}
    wins = {f"{b}, {r}": t[r]["every clip"] for b, t in out["with the filter against the same encoder"].items() if b in HEADLINE for r in ("whole", "band")}
    out["R1"] = {"rule": "below 0% on every clip, against both headline encoders, over the whole range and in the streaming band",
                 "passed": bool(wins) and all(s["scored"] and not s["losses"] for s in wins.values()),
                 "rows": {k: {"wins": s.get("wins", 0), "scored": s["scored"], "clips": s["clips"], "losses": s.get("losses", []), "not_scored": s["not_scored"]} for k, s in wins.items()}}
    out["flags"] = flags(data)
    return out


# --------------------------------------------------------------------------------------------


def row(name: str, s: dict) -> str:
    if not s["scored"]:
        return f"  {name:42} no clip could be scored"
    low, high = s["interval"]
    return (f"  {name:42} mean {s['mean']:+7.2f}%  [{low:+7.2f}, {high:+7.2f}]  median {s['median']:+7.2f}%  worst {s['worst']:+7.2f}% ({s['worst_clip'].split('/')[1]})"
            f"  wins {s['wins']} of {s['scored']}" + (f", {len(s['not_scored'])} not scored" if s["not_scored"] else ""))


def text(t: dict, suite: str) -> str:
    title = {"whole": "whole range", "band": "streaming band", "middle": "CRF 20 to 44"}
    r1 = t["R1"]
    lines = [f"FINAL TEST, suite {suite}. BD-rate, negative means fewer bits; [95% interval of the mean].", "",
             f"R1 ({r1['rule']}): {'MET' if r1['passed'] else 'NOT MET'}"]
    lines += [f"  {k:42} wins {x['wins']} of {x['scored']} scored, {x['clips']} clips" + (f"; loses on {', '.join(x['losses'])}" if x["losses"] else "")
              + (f"; not scored: {', '.join(x['not_scored'])}" if x["not_scored"] else "") for k, x in r1["rows"].items()]
    for part in ("with the filter against the same encoder", "viewer scores", "size switching", "against another encoder", "streaming ladder"):
        for name, parts in t.get(part, {}).items():
            for key, rows in parts.items():
                lines += ["", f"{part.upper()}: {name}, {title[key]}", *(row(n, s) for n, s in rows.items())]
    if c := t.get("constant bitrate"):
        x, m = c["bitrate_error_percent"], c["side_messages_percent"]
        lines += ["", "CONSTANT BITRATE: NVENC, 3 to 8 Mbit/s at 30 frames/s", *(row(n, s) for n, s in c["rate"].items()),
                  f"  gain at the same setting: {c['gain_db_mean']:+.3f} dB",
                  f"  bitrate with the messages against the target: mean {x['mean']:+.1f}%, from {x['lowest']:+.1f}% to {x['highest']:+.1f}%, more than 5% over on {x['over_5_percent']} of {x['points']} points",
                  f"  messages: {m['mean']:.2f}% of the stream on average, {m['highest']:.2f}% at most"]
    for base, clips in t["scene cuts and long clips"].items():
        lines += ["", f"SCENE CUTS AND LONG CLIPS: {base}"]
        for n, x in clips.items():
            whole, band = ("not scored" if x[k] is None else f"{x[k]:+.2f}%" for k in ("whole", "band"))
            after = x.get("after the cut")
            lines.append(f"  {n:42} CRF 20 to 44 {whole}, streaming band {band}" + (f"; the 5 frames after the cut: {after['bits_percent']:.0f}% of the bits, filter {after['gain_db_after_the_cut']:+.3f} dB (elsewhere {after['gain_db_elsewhere']:+.3f})" if after else ""))
    lines += ["", "TO CHECK BY HAND", *(f"  {k}: {len(x)}" + (f" ({', '.join(x[:12])}{', ...' if len(x) > 12 else ''})" if x else "") for k, x in t["flags"].items())]
    return "\n".join(lines) + "\n"


def write(jobs: dict[str, dict], out: Path, suite: str) -> int:
    t = tables(jobs)
    (out / "report.json").write_text(json.dumps(t, indent=1), encoding="utf-8", newline="\n")
    (out / "report.txt").write_text(text(t, suite), encoding="utf-8", newline="\n")
    print(text(t, suite))
    return 0
