"""Steps 1 and 2a of docs/PLAN_more_savings.md on the development sets: the shipped filters with

  today      the shipped sender rule (must reproduce the stored scores of gate H4's scorer)
  sticky     step 1: change the level only when it pays for the message
  corrected  step 2a: sticky, plus a correction of the last layer made from frames already sent

All in one pass over each stream, in decode order, with the exact integer filter and the real
bytes of every side message. Commands:
  units    typical feature sizes of a filter, from the 13 map-fitting clips (never development video)
  cut      the joined clip with a scene cut, and its plain streams
  score    one filter, base and set (resumes; finished points are kept)
  stream   one plain stream with the corrected arm's messages in it, for the player
  verdict  the bars of steps 1 and 2a
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_v2_eval as e  # noqa: E402
from hybrid import fitting_clips, load_tables  # noqa: E402
from nvc.hybrid import correction as co  # noqa: E402
from nvc.hybrid import h264, sei, sender  # noqa: E402
from nvc.hybrid import intfilter as qi  # noqa: E402
from nvc.hybrid.filter import OFF  # noqa: E402
from nvc.hybrid.splitfilter import SplitFilter  # noqa: E402

fair = e.fair
OUT = e.REPO / "outputs" / "p21_more_savings"
CUT = Path("C:/hybrid_scratch/dev_v2/cut")
e.SETS["cut"] = CUT / "manifest.json"
# the filters shipped on 2026-12-24, which steps 1 and 2a measured: they stay, so that `score` and `verdict`
# give those results again. What ships now: SHIPPED in hybrid_live.py; score it with --model and --out
SHIPPED = {"camera1080": "pilot_fix", "cut": "pilot_fix", "screen": "full_fix", "anim": "full_fix",
           "camera720": "light", "camera480": "light"}
BASES = ("x264_lowdelay", "x264_default", "x264_veryfast_lowdelay", "nvenc_lowlatency", "qsv_lowdelay")
VISUAL = "x264_default_visual"
ARMS = ("today", "sticky", "corrected")


def jobs() -> list[tuple[str, str]]:
    """(set, base), the two bars' settings first."""
    first = [(s, b) for b in BASES[:2] for s in ("camera1080", "screen", "camera480", "camera720", "anim", "cut")]
    rest = [(s, b) for b in BASES[2:] for s in ("camera1080", "screen", "camera480", "camera720", "anim")]
    return [*first, ("camera1080", VISUAL), *rest]


def units_path(model: str) -> Path:
    return e.REPO / "configs" / f"hybrid_correction_{model}.json"


def anchors(set_name: str) -> dict:
    path = OUT / "anchors_cut.json" if set_name == "cut" else e.anchors_path(set_name)
    return e.read_json(path)["points"]


def score_file(set_name: str, base: str) -> Path:
    return OUT / "scores" / f"{SHIPPED[set_name]}_{base}_{set_name}.json.gz"


def map_for(model: str, base: str) -> list[int]:
    path = e.map_path(model, base)
    if base == VISUAL and not path.is_file():             # pilot_fix never got a map of its own here
        path = e.map_path(model, "x264_default")
    return sender.load_map(path)


# --------------------------------------------------------------------------------------------


def cmd_units(args) -> int:
    dev = torch.device("cuda")
    for model in ([args.model] if args.model else ("pilot_fix", "full_fix", "light")):
        sf = SplitFilter(load_tables(e.models_dir(model) / "int_tables.npz"), dev)
        table, total, count = map_for(model, "x264_lowdelay"), 0.0, 0
        for clip in fitting_clips():
            raw, w, h = e.pilot.davis_sequence(clip)
            for value in (20, 26, 32, 38, 44):
                stream, decoded = e.map_stream("x264_lowdelay", clip, value, raw, w, h, False)
                pics, dec = h264.parse_stream(stream), fair.split_planes(decoded, w, h)
                for f in range(0, len(pics), 16):
                    a, _ = sf.body(*e.plane_tensors(dec, f, dev), [sender.predicted_level(table, pics[f].qp)])
                    total = total + (a.double() ** 2).mean((0, 2, 3)).cpu().numpy()
                    count += 1
        rms = np.sqrt(total / count)
        e.write_json(units_path(model), {
            "_comment": "docs/PLAN_more_savings.md, step 2: about 1024 / (typical size) of each feature "
                        "before the last layer, and of the constant; from the 13 map-fitting clips",
            "model": model, "frames": count, "units": co.units_from_rms(rms).tolist()})
        print(model, count, "frames, typical sizes", np.round(np.sort(rms), 1).tolist(), flush=True)
    return 0


def cmd_cut(args) -> int:
    """CityAlley's first 48 frames, then RaceNight's first 48, as one clip."""
    vs = {v.name: v for v in e.videos("camera1080")}
    a, b = vs["CityAlley"], vs["RaceNight"]
    if (a.width, a.height, a.fps) != (b.width, b.height, b.fps):
        raise SystemExit(f"the two clips differ: {a} {b}")
    raw = np.concatenate([fair.read_yuv(a, 48), fair.read_yuv(b, 48)])
    CUT.mkdir(parents=True, exist_ok=True)
    name = f"Cut_{a.width}x{a.height}_{a.fps:g}fps_96f.yuv"
    raw.tofile(CUT / name)
    e.write_json(CUT / "manifest.json", {
        "set": "cut", "plan": "docs/PLAN_more_savings.md step 2a", "preparation": cmd_cut.__doc__,
        "videos": [{"name": "Cut", "path": name, "width": a.width, "height": a.height, "fps": a.fps,
                    "frames": 96, "sha256": hashlib.sha256(raw.tobytes()).hexdigest()}]})
    v, data = e.videos("cut")[0], {"set": "cut", "points": {"Cut": {}}}

    for base in BASES[:2]:                                # one at a time: four at once ran out of memory
        for value in e.POINTS:
            point = fair.encode_anchor(v, fair.ARMS[base], value, e.stream_path("cut", "Cut", base, value))
            data["points"]["Cut"].setdefault(base, []).append({**point, "value": value})
    e.write_json(OUT / "anchors_cut.json", data)
    print("cut: 26 plain streams", flush=True)
    return 0


# --------------------------------------------------------------------------------------------


class Coded:
    """One plain stream and its decoded frames, with all that the sender's rules need to know about them."""

    def __init__(self, value, stream: bytes, decoded: np.ndarray, v) -> None:
        self.value, self.stream = value, stream
        self.dec = fair.split_planes(decoded, v.width, v.height)
        self.pics = h264.parse_stream(self.stream)
        flat = decoded.reshape(v.frames, -1)
        self.crc = [zlib.crc32(x) for x in flat]
        splitter = sei.AccessUnitSplitter()
        self.sizes = [len(au) for au in [*splitter.feed(self.stream), *splitter.flush()]]
        if not len(self.sizes) == len(self.pics) == v.frames:
            raise RuntimeError(f"{v.name} {value}: {len(self.sizes)} access units, {len(self.pics)} pictures, {v.frames} frames")
        self.order = sorted(range(v.frames), key=lambda f: self.pics[f].decode_index)
        seen, self.idr = set(), set()
        for f in self.order:
            p = self.pics[f]
            if p.slice_type == "I" and p.idr_period not in seen:
                self.idr.add(f)
            seen.add(p.idr_period)


class Point(Coded):
    """One of the development sets' streams, read and decoded (in a second thread, while the GPU scores)."""

    def __init__(self, set_name, v, base, anchor) -> None:
        path = e.stream_path(set_name, v.name, base, anchor["value"])
        decoded = fair.decode_stream(path)
        if hashlib.sha256(decoded.tobytes()).hexdigest() != anchor["decoded_sha256"]:
            raise RuntimeError(f"{path} does not decode to the anchor's frames")
        super().__init__(anchor["value"], path.read_bytes(), decoded, v)


def psnr_rows(planes, src) -> torch.Tensor:
    """[k, 3] PSNR per plane, as fair.plane_psnr (exact sums)."""
    out = []
    for p, s in zip(planes, src):
        mse = (p - s).square().sum((1, 2, 3), dtype=torch.float64) / s[0].numel()
        out.append((10 * torch.log10(255.0 ** 2 / mse)).nan_to_num(posinf=fair.PSNR_CAP).clamp(max=fair.PSNR_CAP))
    return torch.stack(out, 1)


@torch.no_grad()
def score_point(sf: SplitFilter, version: int, table, units, v, src, pt: Coded, keep: bool, repeat: bool = True, measure=None, only_corrected: bool = False):
    """`keep`: VMAF NEG of the last two arms. `measure`: a function of the corrected arm's pictures (one flat 4:2:0
    row per frame) that returns more results for it. `only_corrected`: leave the other two arms out (the final test);
    the corrected arm's numbers do not depend on them."""
    dev, size, arms = sf.device, (v.height, v.width), ARMS[2:] if only_corrected else ARMS
    sticky, rules, layer, messages = sender.StickyLevel(), co.SenderRules(version, units, v.fps, repeat), None, []
    side = dict.fromkeys(arms, 0)
    psnr = {a: np.zeros((v.frames, 3)) for a in (*arms, "off")}
    state = {a: [0] * v.frames for a in arms}
    sent, last, before = [], None, None
    outs = {a: np.empty((v.frames, v.frame_bytes), np.uint8) for a in arms if a == "corrected" and measure or a != "today" and keep}
    for f in pt.order:
        s8, d8 = e.plane_tensors(src, f, dev), e.plane_tensors(pt.dec, f, dev)
        s, d = [x.float() for x in s8], [x.float() for x in d8]
        free, crc, nbytes = f in pt.idr, pt.crc[f], pt.sizes[pt.pics[f].decode_index]
        tried = sender.candidates(sender.predicted_level(table, pt.pics[f].qp))
        mine = rules.levels(tried)
        both = mine if only_corrected else sorted({*sticky.levels(tried), *mine})
        h, planes = sf.body(*d8, both)
        out, exact = sf.tail(h, planes)
        pic = sf.shuffled(out, *size)
        rows = torch.cat([psnr_rows(pic, s), psnr_rows(d, s)]).cpu().numpy()
        base = {**{lv: rows[i] for i, lv in enumerate(both)}, OFF: rows[-1]}
        points = {lv: sender.weighted(r) for lv, r in base.items()}
        psnr["off"][f] = rows[-1]

        if not only_corrected:
            level = sender.pick({lv: points[lv] for lv in (*tried, OFF)})
            if free or level != last:
                side["today"] += len(sei.sei_nal(version, level, crc))
            last = level
            psnr["today"][f], state["today"][f] = base[level], level

            old = sticky.last
            level = sticky.choose({lv: points[lv] for lv in (*sticky.levels(tried), OFF)}, free, nbytes)
            if free or level != old:
                side["sticky"] += len(sei.sei_nal(version, level, crc))
            psnr["sticky"][f], state["sticky"][f] = base[level], level

        # the corrected arm: may a correction from past frames go out with this one?
        y = d[0][..., ::4, ::4]
        if before is not None:
            rules.moved(float((y - before).abs().mean()))
        before = y
        rows_of = {lv: both.index(lv) for lv in mine}
        idx = list(rows_of.values())

        def with_layer(tail):
            o, _ = sf.tail(h[idx], planes, tail)
            p = sf.shuffled(o, *size)
            r = psnr_rows(p, s).cpu().numpy()
            return p, {lv + co.CORRECTED: r[i] for i, lv in enumerate(mine)}
        pics, extra = with_layer(layer) if rules.held else (None, {})
        new, new_extra = rules.propose(), {}
        if new is not None:
            q, step = co.decode(new[0], len(units) - 1)           # what the player gets
            new_layer = sf.prepare(co.fold(sf.tables["layers"]["tail"], q, step, units), len(units) - 1)
            new_pics, new_extra = with_layer(new_layer)
        corrections = len(rules.sent_bytes)
        level, message = rules.decide(free, lambda: crc, nbytes, {lv: points[lv] for lv in (*mine, OFF)},
                                      *({k & 15: sender.weighted(r) for k, r in x.items()} for x in (extra, new_extra)))
        if rules.new_taken:
            pics, extra, layer = new_pics, new_extra, new_layer
        if len(rules.sent_bytes) > corrections:
            sent.append((f, rules.sent_bytes[-1]))
        if message is not None:
            side["corrected"] += len(message)
        messages.append(message)
        used = level != OFF and bool(level & co.CORRECTED)
        psnr["corrected"][f], state["corrected"][f] = (extra if used else base)[level], level
        def picture(planes_, i):
            return np.concatenate([p[i, 0].byte().cpu().numpy().ravel() for p in planes_])
        if "sticky" in outs:
            outs["sticky"][f] = picture(d, 0) if state["sticky"][f] == OFF else picture(pic, both.index(state["sticky"][f]))
        if "corrected" in outs:
            outs["corrected"][f] = (picture(d, 0) if level == OFF else
                                    picture(pics, mine.index(level & 15)) if used else picture(pic, both.index(level)))

        i = both.index(max(tried, key=lambda lv: points[lv]))     # what this frame adds to the sums
        a = torch.cat([h[i].flatten(1), torch.ones(1, h[i][0].numel(), device=dev)])
        r = (qi._filter_planes_t(sf.cfg, *s8)[0] - exact[i]).flatten(1).float()
        rules.add((a @ a.T).double().cpu().numpy(), (a @ r.T).double().cpu().numpy(),
                  r.square().sum(1, dtype=torch.float64).cpu().numpy(), a.shape[1])

    pixels, result = v.width * v.height * v.frames, {"value": pt.value, "bytes": len(pt.stream), "sent": sent, "messages": messages}
    for a in arms:
        y, u, w = psnr[a].mean(0)
        result[a] = {"side_bytes": side[a], "bpp": (len(pt.stream) + side[a]) * 8 / pixels, "psnr_y": y, "psnr_u": u,
                     "psnr_v": w, "psnr_yuv": fair.psnr_yuv(y, u, w), "state": state[a],
                     "frame_psnr": [round(float(x), 4) for x in psnr[a] @ np.array([6, 1, 1]) / 8]}
        if keep and a != "today":
            result[a]["vmaf_neg"] = e.vmaf_neg(v.path, outs[a], v)
    y, u, w = psnr["off"].mean(0)
    result["off"] = {"bpp": len(pt.stream) * 8 / pixels, "psnr_y": y, "psnr_u": u, "psnr_v": w, "psnr_yuv": fair.psnr_yuv(y, u, w),
                     "frame_psnr": [round(float(x), 4) for x in psnr["off"] @ np.array([6, 1, 1]) / 8]}
    if measure:
        result["corrected"] |= measure(outs["corrected"])
    return result


def check_today(result: dict, stored: dict | None) -> str:
    if stored is None:
        return "no stored score"
    db = abs(result["today"]["psnr_yuv"] - stored["rule"]["psnr_yuv"])
    by = result["today"]["side_bytes"] - stored["rule"]["side_bytes"]
    if db > 1e-4 or abs(by) > 62:
        raise RuntimeError(f"today's rule does not reproduce the stored score: {db:.6f} dB, {by} bytes")
    return f"same as stored ({db:.1e} dB, {by:+d} B)"


def cmd_stream(args) -> int:
    """One of the plain streams with the scorer's own messages in it, as a player would get it."""
    model = SHIPPED[args.set]
    v = next(x for x in e.videos(args.set) if args.video in x.name)
    anchor = next(a for a in anchors(args.set)[v.name][args.base] if a["value"] == args.value)
    pt = Point(args.set, v, args.base, anchor)
    r = score_point(SplitFilter(load_tables(e.models_dir(model) / "int_tables.npz"), torch.device("cuda")), e.MODELS[model],
                    map_for(model, args.base), np.array(e.read_json(units_path(model))["units"]), v,
                    fair.split_planes(fair.read_yuv(v), v.width, v.height), pt, False)
    splitter = sei.AccessUnitSplitter()
    units = [*splitter.feed(pt.stream), *splitter.flush()]
    args.out.write_bytes(b"".join(au if m is None else sei.insert(au, m) for au, m in zip(units, r["messages"], strict=True)))
    used = sum(s != OFF and bool(s & co.CORRECTED) for s in r["corrected"]["state"])
    print(f"{args.out}: {v.name} {args.base} {args.value}, {v.width}x{v.height}, {v.frames} frames, {used} of them corrected, "
          f"{sum(p.slice_type == 'B' for p in pt.pics)} B-frames")
    return 0


def cmd_score(args) -> int:
    dev = torch.device("cuda")
    part, parts = args.part
    for set_name, base in ([(args.set, args.base)] if args.set else jobs()[part::parts]):
        model = args.model or SHIPPED[set_name]
        path, table = args.out or score_file(set_name, base), map_for(model, base)
        data = e.read_json(path, {"model": model, "base": base, "set": set_name, "points": {}})
        units = np.array(e.read_json(units_path(model))["units"])
        sf = SplitFilter(load_tables(e.models_dir(model) / "int_tables.npz"), dev)
        old = {} if set_name == "cut" else (e.read_json(e.score_path(model, base, set_name)) or {}).get("points", {})
        plain, values = anchors(set_name), [int(x) for x in args.values.split(",")] if args.values else e.POINTS
        for v in e.videos(set_name):
            if args.video and args.video not in v.name:
                continue
            done = {p["value"] for p in data["points"].get(v.name, [])}
            todo = [a for a in plain[v.name][base] if a["value"] in values and a["value"] not in done]
            if not todo:
                continue
            src = fair.split_planes(fair.read_yuv(v), v.width, v.height)
            with ThreadPoolExecutor(1) as ex:
                waiting = ex.submit(Point, set_name, v, base, todo[0])
                for k, anchor in enumerate(todo):
                    pt, started = waiting.result(), time.time()
                    if k + 1 < len(todo):
                        waiting = ex.submit(Point, set_name, v, base, todo[k + 1])
                    r = score_point(sf, e.MODELS[model], table, units, v, src, pt, base == VISUAL, not args.no_repeat)
                    r.pop("messages")
                    stored = next((p for p in old.get(v.name, []) if p["value"] == pt.value), None)
                    note = check_today(r, stored)
                    data["points"].setdefault(v.name, []).append(r)
                    data["points"][v.name].sort(key=lambda p: p["value"])
                    e.write_json(path, data)
                    print(f"[{model}/{base}/{set_name}] {v.name} {pt.value}: plain {anchor['psnr_yuv']:.3f}  "
                          + "  ".join(f"{a} {r[a]['psnr_yuv'] - anchor['psnr_yuv']:+.3f} dB {r[a]['side_bytes']} B"
                                      for a in ARMS) + f"  {len(r['sent'])} corrections  {note}  "
                          f"{time.time() - started:.0f} s", flush=True)
    print("ALL SCORES DONE", flush=True)
    return 0


# --------------------------------------------------------------------------------------------


def rates(set_name: str, base: str, arm: str, metric: str = "psnr_yuv") -> dict[str, float] | None:
    data = e.read_json(score_file(set_name, base))
    if data is None:
        return None
    plain, out = anchors(set_name), {}
    for name, points in data["points"].items():
        have = {p["value"] for p in points}
        a = [p for p in plain[name][base] if p["value"] in have]
        if len(have) >= 5:
            out[name] = fair.compare(fair.curve_of(a, metric), fair.curve_of([p[arm] for p in points], metric),
                                     band=None)["bd_rate"]
    return out


def cmd_verdict(args) -> int:
    lines, fail1, fail2, table = [], [], [], {}
    complete = True
    for set_name, base in jobs():
        data = e.read_json(score_file(set_name, base))
        n = sum(len(p) for p in data["points"].values()) if data else 0
        want = len(e.videos(set_name)) * len(e.POINTS)
        if n < want:
            complete = False
            lines.append(f"{set_name:11}{base:24} {n} of {want} points")
            if n == 0:
                continue
        metric = "vmaf_neg" if base == VISUAL else "psnr_yuv"
        per = {a: rates(set_name, base, a, metric) for a in (ARMS[1:] if base == VISUAL else ARMS)}
        if not all(per.values()):
            continue
        mean = {a: e.mean(p.values()) for a, p in per.items()}
        table[f"{set_name}/{base}"] = {"per_video": per, "mean": mean}
        lines.append(f"{set_name:11}{base:24}" + "".join(f" {a} {mean[a]:+7.2f}% (worst {max(per[a].values()):+6.2f}%)" for a in per)
                     + ("  VMAF NEG" if metric == "vmaf_neg" else ""))
        where = f"{set_name}/{base}"
        if base == VISUAL:
            if mean["corrected"] > mean["sticky"] + 0.3:
                fail2.append(f"{where}: VMAF NEG {mean['corrected'] - mean['sticky']:+.2f} points")
            continue
        if set_name != "cut":
            if mean["sticky"] > mean["today"] + 0.05:
                fail1.append(f"{where}: {mean['sticky'] - mean['today']:+.2f} points")
            if base == "x264_default":
                fail1 += [f"{where}/{v}: {x:+.2f}%" for v, x in per["sticky"].items() if x >= 0]
            if mean["corrected"] > mean["sticky"]:
                fail2.append(f"{where}: mean {mean['corrected'] - mean['sticky']:+.2f} points")
        fail2 += [f"{where}/{v}: {per['corrected'][v] - x:+.2f} points" for v, x in per["sticky"].items()
                  if per["corrected"][v] > x + 0.1]
    key = table.get("camera1080/x264_lowdelay", {}).get("mean")
    if key and key["corrected"] > key["sticky"] - 1.0:
        fail2.append(f"camera x264 low-delay gains {key['sticky'] - key['corrected']:.2f} points (bar 1.0)")
    head = "" if complete else "NOT COMPLETE, so far: "
    text = "\n".join([f"{head}STEP 1 {'PASSED' if not fail1 else 'FAILED: ' + '; '.join(fail1)}",
                      f"{head}STEP 2a {'PASSED' if not fail2 else 'FAILED: ' + '; '.join(fail2)}", *lines])
    print(text)
    if complete:
        (OUT / "verdict.txt").write_text(text + "\n", encoding="utf-8")
        e.write_json(OUT / "verdict.json", {"step1_failed": fail1, "step2a_failed": fail2, "results": table})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cut", "verdict"):
        sub.add_parser(name)
    sub.add_parser("units").add_argument("--model", choices=list(e.MODELS), help="only this filter")
    s = sub.add_parser("stream")
    s.add_argument("--set", choices=sorted(SHIPPED), required=True)
    s.add_argument("--base", choices=[*BASES, VISUAL], required=True)
    s.add_argument("--video", required=True)
    s.add_argument("--value", type=int, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", choices=list(e.MODELS), help="this filter instead of the shipped one (needs --set and --out)")
    s.add_argument("--set", choices=sorted(e.SETS))
    s.add_argument("--base", choices=[*BASES, VISUAL], default="x264_lowdelay")
    s.add_argument("--video")
    s.add_argument("--values")
    s.add_argument("--out", type=Path)
    s.add_argument("--no-repeat", action="store_true", help="the correction stays at keyframes, as step 2a was measured")
    s.add_argument("--part", type=lambda x: tuple(int(k) for k in x.split("/")), default=(0, 1),
                   help="k/n: every n-th setting from the k-th, for n processes at once")
    args = ap.parse_args()
    if args.cmd == "score" and args.model and not (args.set and args.out):
        ap.error("--model needs --set and --out: the shipped filters' scores must stay what they are")
    return {"units": cmd_units, "cut": cmd_cut, "stream": cmd_stream, "score": cmd_score, "verdict": cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
