"""Step 2b of docs/PLAN_more_savings.md: corrections of the filter in the player and the live sender.

    python scripts/hybrid_s2b.py streams                 # the test streams in C:/hybrid_scratch/web (s2b_*)
    python scripts/hybrid_s2b.py exact rtx|intel         # pass mark 1: every frame in Chrome on that chip against the
        64-bit reference: camera (starts in the middle), screen (B-frames), light, and the two older check streams
    python scripts/hybrid_s2b.py speed rtx|intel         # pass mark 2: 60 s, 1080p60 on the RTX, 720p30 on Intel
    python scripts/hybrid_s2b.py damage                  # pass mark 4's last part: 1,000 damaged streams in Chrome
    python scripts/hybrid_s2b.py savings live|scorer     # pass mark 5: the four camera clips at every quality through the
        live sender (NVENC), scored as a player sees them; and the scorer on the same settings with the same rules
    python scripts/hybrid_s2b.py verdict                 # pass marks 1, 2, 4 (browser) and 5 from the reports

Results in outputs/p21_more_savings/step2b (`--out DIR` for trials).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_broken as hb  # noqa: E402
import hybrid_h3 as h3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "p21_more_savings" / "step2b"
WEB = Path("C:/hybrid_scratch/web")
PY = sys.executable
FILE = "decoder=software&stream=/scratch/"
# name -> (stream, width, height); the last two are the older check streams (21-byte messages)
EXACT = {"camera": ("s2b_camera.ts", 1920, 1080), "screen": ("s2b_screen.mp4", 1920, 1080), "light": ("s2b_light.ts", 1280, 720),
         "old_light": ("player_light_720p.ts", 1280, 720), "old_camera": ("player_pilot_1080p_tampered.ts", 1920, 1080)}
SPEED = {"rtx": ("s2b_speed_1080p60.ts", 1920, 1080, 60), "intel": ("s2b_speed_720p30.ts", 1280, 720, 30)}


def run(*args) -> None:
    subprocess.run([PY, "-W", "ignore", *map(str, args)], check=True, cwd=ROOT)


def cmd_streams(_args) -> int:
    import hybrid_plain_runs as runs
    from nvc.hybrid import sei  # noqa: F401
    small = ["--width", 1280, "--height", 720, "--sources", *runs.CAMERA]
    live = ["scripts/hybrid_live.py", "run", "--name", "s2b_stream", "--unpaced", "--report", WEB / "s2b_stream.json"]
    camera = ["--model", "pilot_fix"]                            # the shipped camera filter of that day
    run("scripts/hybrid_savings.py", "stream", "--set", "screen", "--base", "x264_default", "--video", "slides", "--value", 38, "--out", WEB / "s2b_screen.264")
    run(*live, "--seconds", 6, "--value", 3000, "--stream", WEB / "s2b_camera.264", *camera)
    run(*live, "--seconds", 4, "--value", 1500, "--stream", WEB / "s2b_light.264", *small)
    run(*live, "--seconds", 62, "--value", 1500, "--stream", WEB / "s2b_speed_720p30.264", *small)
    run(*live, "--seconds", 62, "--fps", 60, "--value", 6000, "--stream", WEB / "s2b_speed_1080p60.264", *camera)
    for name, fps in (("s2b_screen.mp4", 30), ("s2b_camera.ts", 30), ("s2b_light.ts", 30), ("s2b_speed_720p30.ts", 30), ("s2b_speed_1080p60.ts", 60)):
        run("scripts/hybrid_live.py", "mux", "--video", (WEB / name).with_suffix(".264"), "--out", WEB / name, "--fps", fps)
    whole = (WEB / "s2b_camera.ts").read_bytes()                # a viewer who comes in in the middle of a picture
    (WEB / "s2b_camera.ts").write_bytes(whole[188 * (len(whole) // 188 * 27 // 100):])
    return 0


def cmd_exact(args) -> int:
    names = args.only or list(EXACT)
    ok = hb.chrome({f"exact_{n}_{args.chip}": f"{FILE}{EXACT[n][0]}&mode=verify" for n in names}, args.chip)
    for n in names if ok else []:
        stream, w, h = EXACT[n]
        r = subprocess.run([PY, "-W", "ignore", "scripts/hybrid_player_check.py", "--results", str(args.out / f"web_exact_{n}_{args.chip}.json"),
                            "--stream", str(WEB / stream), "--width", str(w), "--height", str(h),
                            "--out", str(args.out / f"exact_{n}_{args.chip}.json")], cwd=ROOT)
        ok &= r.returncode == 0
    return 0 if ok else 1


def cmd_speed(args) -> int:
    stream, w, h, fps = SPEED[args.chip]
    name = f"speed_{args.chip}"
    # 61: the first 10 frames only warm the player up and are not counted; at least 60 s must be
    if not hb.chrome({name: f"{FILE}{stream}&mode=play&seconds=61"}, args.chip):
        return 1
    r = json.loads((args.out / f"web_{name}.json").read_text(encoding="utf-8"))
    rows = r["frames"]
    bare = [x["i"] for x in rows if x["level"] not in (None, 15) and x["shown"] != "filter"]
    late = r["counts"]["late"]
    report = {"stream": stream, "size": [w, h], "fps": fps, "gpu": r["gpu"], "frames": len(rows), "late": late, "shown_without_filter": len(bare),
              "corrected": sum(x["shown"] == "filter" and x.get("correction") is not None for x in rows), "crc_mismatches": r["counts"]["crc_mismatch"],
              "hidden": r["hidden_during_run"], "errors": r["errors"], "share": (late + len(bare)) / len(rows),
              "passed": len(rows) >= 60 * fps - 1 and (late + len(bare)) / len(rows) < 0.01 and not r["errors"] and not r["hidden_during_run"]}
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    return 0 if report["passed"] else 1


def cmd_damage(args) -> int:
    server = subprocess.Popen([PY, "web/hybrid/serve.py", "--results", str(args.out)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        ok = h3.run_chrome("broken_browser", 900, "http://127.0.0.1:8765/hybrid/broken.html?name=broken_browser&stream=/scratch/broken_corrections.ts"
                           f"&other=/scratch/broken_other.ts&from={args.first}&count={args.count}")
    finally:
        server.kill()
    if not ok:
        return 1
    r = json.loads((args.out / "web_broken_browser.json").read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in r.items() if k not in ("kinds", "user_agent")}))
    return 0 if not r["failures"] and not r["errors"] and not r["unfinished"] and r["cases"] == args.count else 1


NVENC = ("camera1080", "nvenc_lowlatency")


def seen_by_a_player(sf, units, v, src, stream: bytes) -> dict:
    """Quality and bytes of a sent stream: what a player shows, by the messages in it, with the exact integer
    filter; and the same stream without messages and filter."""
    import hybrid_savings as hs
    import torch
    from nvc.hybrid import correction as co, sei
    e, fair = hs.e, hs.fair
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         input=stream, capture_output=True, check=True).stdout
    dec = fair.split_planes(raw, v.width, v.height)
    splitter, tracker = sei.AccessUnitSplitter(), sei.Tracker()
    aus = [*splitter.feed(stream), *splitter.flush()]
    if not len(aus) == len(dec[0]) == v.frames:
        raise SystemExit(f"{len(aus)} access units, {len(dec[0])} pictures")
    rows, off, held, layer, corrected, side_bytes, plain = [], [], None, None, 0, 0, []
    for f, au in enumerate(aus):
        side = sei.read_side(au)
        now = tracker.next(side, sei.is_idr(au))
        bare = b"".join(b"\x00\x00\x00\x01" + n for n in sei.split_nals(au) if sei.parse_sei(n) is None)
        plain.append(bare)
        if side is not None and (side.crc != sei.frame_crc(*(p[f] for p in dec)) or now.unknown):
            raise SystemExit(f"picture {f}: its message does not fit")
        s, d8 = [x.float() for x in e.plane_tensors(src, f, sf.device)], e.plane_tensors(dec, f, sf.device)
        off.append(hs.psnr_rows([x.float() for x in d8], s)[0])
        if now.level == sei.OFF:
            rows.append(off[-1])
            continue
        if now.data and now.data != held:
            q, step = co.decode(now.data, len(units) - 1)
            held, layer = now.data, sf.prepare(co.fold(sf.tables["layers"]["tail"], q, step, units), len(units) - 1)
        h, planes = sf.body(*d8, [now.level])
        out, _ = sf.tail(h, planes, layer) if now.data else sf.tail(h, planes)
        rows.append(hs.psnr_rows(sf.shuffled(out, v.height, v.width), s)[0])
        corrected += bool(now.data)
    result, pixels = {"corrected": corrected}, v.width * v.height * v.frames
    for name, r, size in (("plain", off, sum(map(len, plain))), ("sent", rows, len(stream))):
        y, u, w = torch.stack(r).mean(0).tolist()
        result[name] = {"bytes": size, "bpp": size * 8 / pixels, "psnr_yuv": fair.psnr_yuv(y, u, w)}
    return result


def cmd_savings(args) -> int:
    import hybrid_live as hl
    import hybrid_savings as hs
    import torch
    set_name, base = NVENC
    if args.who == "scorer":
        return subprocess.run([PY, "-W", "ignore", "scripts/hybrid_savings.py", "score", "--set", set_name, "--base", base, "--out",
                               str(args.out / f"savings_scorer_{args.video}.json"), "--video", args.video], cwd=ROOT).returncode
    from nvc.hybrid import live, wgpu_filter as wf
    e, model = hs.e, hs.SHIPPED[set_name]
    units, table = e.read_json(hs.units_path(model))["units"], hs.map_for(model, base)
    sf = hs.SplitFilter(hs.load_tables(e.models_dir(model) / "int_tables.npz"), torch.device("cuda"))
    data = e.read_json(args.out / f"savings_live_{args.video}.json", {"points": []})
    v = next(x for x in e.videos(set_name) if args.video in x.name)
    src, gf = hs.fair.split_planes(hs.fair.read_yuv(v), v.width, v.height), None
    for value in args.values or e.POINTS:
        if any(p["value"] == value for p in data["points"]):
            continue
        started = time.time()
        gf = gf or wf.GpuFilter(ROOT / "web" / "hybrid" / hl.WEB_MODELS[model], v.width, v.height, adapter=wf.pick_adapter(), slots=4, corrections=True)
        rule = live.CorrectingRule(gf, table, hl.MODELS[model][1], units, v.fps)
        out = WEB / f"s2b_savings_{v.name}_{value}.264"
        got = live.run(live.LiveConfig([Path(v.path)], v.width, v.height, fps=v.fps, frames=v.frames, base=base, value=value, paced=False), rule, hl.MODELS[model][1], out)
        point = {"value": value, **seen_by_a_player(sf, np.array(units), v, src, out.read_bytes()), "side_bytes": got["summary"]["side_bytes"],
                 "states": [r["level"] for r in got["records"]]}
        data["points"].append(point)
        e.write_json(args.out / f"savings_live_{args.video}.json", data)
        print(f"{v.name} {value}: plain {point['plain']['psnr_yuv']:.3f} dB {point['plain']['bytes']} B, sent {point['sent']['psnr_yuv'] - point['plain']['psnr_yuv']:+.3f} dB "
              f"{point['sent']['bytes'] - point['plain']['bytes']:+d} B, {point['corrected']} corrected, {time.time() - started:.0f} s", flush=True)
    return 0


def savings(out: Path) -> dict:
    import hybrid_savings as hs
    e, fair, (set_name, base) = hs.e, hs.fair, NVENC
    result = {}
    for v in e.videos(set_name):
        a, b = (e.read_json(out / f"savings_{who}_{v.name}.json") for who in ("live", "scorer"))
        if not a or not b or not len(a["points"]) == len(b["points"][v.name]) == len(e.POINTS):
            return {"complete": False, "passed": False}
        plain = hs.anchors(set_name)[v.name][base]
        result[v.name] = {
            "live": fair.compare(fair.curve_of([p["plain"] for p in a["points"]]), fair.curve_of([p["sent"] for p in a["points"]]))["bd_rate"],
            "scorer": fair.compare(fair.curve_of(plain), fair.curve_of([p["corrected"] for p in b["points"][v.name]]))["bd_rate"],
            "same_plain_streams": sum(any(q["value"] == p["value"] and q["bytes"] == p["plain"]["bytes"] and abs(q["psnr_yuv"] - p["plain"]["psnr_yuv"]) < 1e-6
                                          for q in plain) for p in a["points"])}
    mean = {k: float(np.mean([r[k] for r in result.values()])) for k in ("live", "scorer")}
    return {"complete": True, "clips": result, "mean": mean, "difference": mean["live"] - mean["scorer"], "passed": abs(mean["live"] - mean["scorer"]) <= 0.1}


def cmd_verdict(args) -> int:
    def read(name):
        p = args.out / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    exact = {f"{n}_{c}": read(f"exact_{n}_{c}.json") for n in EXACT for c in ("rtx", "intel")}
    ok = [r is not None and r["exact"] and (k.startswith("old") or 2 * r["corrected"] >= r["frames_reference"]) for k, r in exact.items()]
    speed = {c: read(f"speed_{c}.json") for c in SPEED}
    web = read("web_broken_browser.json")
    v = {"1 exact": {"passed": all(ok), **{k: r and {x: r[x] for x in ("frames_reference", "corrected", "filtered", "exact", "gpu")} for k, r in exact.items()}},
         "2 speed": {"passed": all(r is not None and r["passed"] for r in speed.values()), **speed},
         "4 damage, browser": {"passed": bool(web) and web["cases"] >= 1000 and not web["failures"] and not web["errors"] and not web["unfinished"],
                               **({k: web[k] for k in ("cases", "checked", "failures", "corrected", "wrong_correction", "decoder_errors", "unfinished")} if web else {})},
         "5 savings": savings(args.out)}
    (args.out / "s2b_verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    for k, r in v.items():
        print(k, "PASSED" if r["passed"] else "NOT PASSED", json.dumps({a: b for a, b in r.items() if a != "passed"}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("streams")
    s = sub.add_parser("exact")
    s.add_argument("chip", choices=["rtx", "intel"])
    s.add_argument("--only", nargs="*", choices=list(EXACT))
    sub.add_parser("speed").add_argument("chip", choices=["rtx", "intel"])
    s = sub.add_parser("damage")
    s.add_argument("--first", type=int, default=7000000)
    s.add_argument("--count", type=int, default=1000)
    s = sub.add_parser("savings")
    s.add_argument("who", choices=["live", "scorer"])
    s.add_argument("--video", required=True, choices=["CityAlley", "FlowerKids", "RaceNight", "SunBath"])
    s.add_argument("--values", nargs="*", type=int)
    sub.add_parser("verdict")
    for s in sub.choices.values():
        s.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h3.RESULTS = args.out
    return {"streams": cmd_streams, "exact": cmd_exact, "speed": cmd_speed, "damage": cmd_damage, "savings": cmd_savings,
            "verdict": cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
