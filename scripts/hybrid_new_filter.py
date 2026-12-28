"""The checks of a new filter before it becomes a shipped one (docs/PLAN_more_savings.md: "Trial C into the
project", marks fixed on 2026-12-27, and "The new light filter into the project", marks fixed on 2026-12-28,
both before any of these runs).

    python scripts/hybrid_new_filter.py [--filter s3_c|light_fix] COMMAND
      neg              VMAF NEG on camera, the new filter and the one it replaces
      content [FILTER] light_fix only: both filters on screen and animation at 720p, five bases (or one filter)
      streams          the test streams with its version, from the live sender (C:/hybrid_scratch/web)
      sender           gate H6's test, 5 minutes beside the fixed load
      exact rtx|intel  in the player: streams with corrections, the new version and the old one
      bits rtx|intel   every level: the 52 development points (scripts/hybrid_bitexact.py)
      speed            60 s with corrections in the player: 1080p60 on the RTX, or 720p30 on the Intel chip (light_fix)
      verdict          exit 3: a mark is missed or a check is missing

exact, bits and speed open Chrome: the screen must be on and unlocked. Nothing else may use the graphics card.
Results in outputs/p21_more_savings/trial_c or light_fix; every check is run again when called again.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_bitexact as bx  # noqa: E402
import hybrid_h3 as h3  # noqa: E402
import hybrid_live as hl  # noqa: E402
import hybrid_s2b as s2b  # noqa: E402

# old: the filter it replaces, and that one's stream of step 2b; kbits: of the stream for exactness, for speed, of the sender's test;
# chip: where speed is measured; neg: the camera set for VMAF NEG; contents: the other sets it must do well on
FILTERS = {"s3_c": {"old": "pilot_fix", "stream": "camera", "out": "trial_c", "size": (1920, 1080), "fps": 60, "kbits": (3000, 6000, 6000),
                    "chip": "rtx", "neg": "camera1080", "contents": ()},
           "light_fix": {"old": "light", "stream": "light", "out": "light_fix", "size": (1280, 720), "fps": 30, "kbits": (1500, 1500, 3000),
                         "chip": "intel", "neg": "camera720", "contents": ("screen720", "anim720")}}
WORSE = 0.3                                        # points, as for steps 1 and 2a: not more than this worse
MISSED = 3
STREAMS_2B = dict(s2b.EXACT)


def choose(name: str) -> None:
    global NEW, OLD, OUT, CASE, CAMERA, FAST, SENDER
    CASE = FILTERS[name]
    NEW, OLD, OUT = name, CASE["old"], ROOT / "outputs" / "p21_more_savings" / CASE["out"]
    (w, h), fps = CASE["size"], CASE["fps"]
    CAMERA, FAST = f"new_{NEW}_camera", f"new_{NEW}_speed_{h}p{fps}"
    s2b.EXACT = {"new": (f"{CAMERA}.ts", w, h), "old": STREAMS_2B[CASE["stream"]]}
    s2b.SPEED = {CASE["chip"]: (f"{FAST}.ts", w, h, fps)}
    SENDER = f"new_{NEW}"                          # its reports lie beside gate H6's, where hybrid_live.py reads them


choose("s3_c")


def read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def source() -> list:
    """The sender's arguments for the size: at 720p the camera videos made for it."""
    import hybrid_plain_runs as runs
    return ["--width", 1280, "--height", 720, "--sources", *runs.CAMERA] if CASE["size"] == (1280, 720) else []


def cmd_streams(_args) -> int:
    live = ["scripts/hybrid_live.py", "run", "--model", NEW, "--name", "new_stream", "--unpaced", "--report", s2b.WEB / "new_stream.json", *source()]
    s2b.run(*live, "--seconds", 6, "--value", CASE["kbits"][0], "--stream", s2b.WEB / f"{CAMERA}.264")
    s2b.run(*live, "--seconds", 62, "--fps", CASE["fps"], "--value", CASE["kbits"][1], "--stream", s2b.WEB / f"{FAST}.264")
    for name, fps in ((CAMERA, 30), (FAST, CASE["fps"])):
        s2b.run("scripts/hybrid_live.py", "mux", "--video", s2b.WEB / f"{name}.264", "--out", s2b.WEB / f"{name}.ts", "--fps", fps)
    whole = (s2b.WEB / f"{CAMERA}.ts").read_bytes()             # a viewer who comes in in the middle of a picture
    (s2b.WEB / f"{CAMERA}.ts").write_bytes(whole[188 * (len(whole) // 188 * 27 // 100):])
    return 0


def cmd_exact(args) -> int:
    args.only = None
    return s2b.cmd_exact(args)


def cmd_bits(args) -> int:
    name, page = bx.name(NEW, args.chip), bx.page(NEW, args.chip)
    if args.chip == "intel":
        page += "&power=low-power"
        h3.CHROME_FLAGS = ["--force-low-power-gpu", *(f for f in h3.CHROME_FLAGS if f != "--force-high-performance-gpu")]
    server = subprocess.Popen([sys.executable, "web/hybrid/serve.py", "--results", str(OUT)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        if not h3.run_chrome(name, 1800, page):
            print(name, "NO RESULT")
            return 1
    finally:
        server.kill()
    bx.RESULTS = OUT
    return bx.cmd_reference(argparse.Namespace(model=[NEW], gpu=args.chip, device="cuda"))


def cmd_sender(_args) -> int:
    """hybrid_live.py's own order: the load alone for 30 s, then beside the sender's 5 minutes."""
    load = [sys.executable, "-W", "ignore", "scripts/hybrid_live.py", "load"]
    subprocess.run([*load, "--seconds", "30", "--out", str(hl.RESULTS / f"{SENDER}_load_alone.json")], cwd=ROOT, check=True)
    stop = OUT / "stop_load"
    stop.unlink(missing_ok=True)
    beside = subprocess.Popen([*load, "--seconds", "900", "--stop-file", str(stop), "--out", str(hl.RESULTS / f"{SENDER}_load.json")], cwd=ROOT)
    try:
        time.sleep(8)
        s2b.run("scripts/hybrid_live.py", "run", "--name", SENDER, "--model", NEW, "--value", CASE["kbits"][2], *source())
    finally:
        stop.touch()
        beside.wait(timeout=60)
        stop.unlink(missing_ok=True)
    s2b.run("scripts/hybrid_live.py", "verdict", "--name", SENDER, "--model", NEW)
    return 0 if read(hl.RESULTS / f"{SENDER}_verdict.json")["passed"] else 1


def cmd_neg(_args) -> int:
    import hybrid_savings as hs
    import hybrid_step3 as s3
    return next((r for name in (NEW, OLD) if (r := s3.score(name, hs.VISUAL, CASE["neg"]))), 0)


def cmd_content(args) -> int:
    import hybrid_savings as hs
    import hybrid_step3 as s3
    names = [args.only] if args.only else [NEW, OLD]
    return next((r for name in names for s in CASE["contents"] for b in hs.BASES if (r := s3.score(name, b, s))), 0)


def rates(name: str, base: str, set_name: str, metric: str = "psnr_yuv") -> dict[str, float] | None:
    """BD-rate (%) of each clip against the same encoder without a filter, with the sender as it ships; None until all points are there."""
    import hybrid_savings as hs
    import hybrid_step3 as s3
    data, plain = hs.e.read_json(s3.score_file(name, base, set_name)), hs.anchors(set_name)
    if data is None or set(data["points"]) != set(plain) or any(len(p) != len(hs.e.POINTS) for p in data["points"].values()):
        return None
    return {v: hs.fair.compare(hs.fair.curve_of(plain[v][base], metric), hs.fair.curve_of([p["corrected"] for p in points], metric), band=None)["bd_rate"]
            for v, points in data["points"].items()}


def compare(new: dict[str, float] | None, old: dict[str, float] | None) -> dict:
    """Not more than 0.3 points worse on the mean; `lost`: the clips that gain with the old filter and lose with the new one."""
    if new is None or old is None:
        return {"passed": False, "complete": False}
    mean = {k: sum(r.values()) / len(r) for k, r in (("new", new), ("old", old))}
    return {"passed": mean["new"] <= mean["old"] + WORSE, "complete": True, "new": new, "old": old, "mean": mean, "points_better": mean["old"] - mean["new"],
            "lost": [v for v in new if old[v] < 0 <= new[v]]}


def judge_content(results: dict[str, dict[str, dict]]) -> dict:
    """`results`: set -> base -> compare(...). Every base of every kind of content has to meet both rules."""
    kinds = {s: bool(b) and all(c["passed"] and not c["lost"] if c["complete"] else False for c in b.values()) for s, b in results.items()}
    return {"passed": bool(kinds) and all(kinds.values()), "kinds": kinds, "results": results}


def judge(exact: dict[str, dict | None], bits: dict | None, speed: dict | None, sender: dict | None, vmaf: dict, content: dict | None = None) -> dict:
    """The marks; `content` only for a filter that has other sets than camera to do well on. At least half of the new stream's
    frames must have been filtered with a correction."""
    streams = bool(exact) and all(r is not None and r["exact"] and (k.startswith("old") or 2 * r["corrected"] >= r["frames_reference"]) for k, r in exact.items())
    marks = {"exact": {"passed": streams and bool(bits and bits["passed"]),
                         "in the player": {k: r and {x: r[x] for x in ("frames_reference", "corrected", "filtered", "exact")} for k, r in exact.items()},
                         "every level": bits and bits["models"][NEW]},
             "speed": {**(speed or {}), "passed": bool(speed and speed["passed"] and speed["corrected"])},
             "sender": {"passed": bool(sender and sender["passed"]), **{k: sender[k] for k in ("frames", "latency_max_s", "latency_median_s") if sender}},
             "VMAF NEG": vmaf, **({} if content is None else {"screen and animation": content})}
    return {"filter": NEW, "replaces": OLD, "passed": all(m["passed"] for m in marks.values()), "marks": marks}


def cmd_verdict(_args) -> int:
    import hybrid_savings as hs
    bx.RESULTS = OUT
    if all((OUT / f"web_{bx.name(NEW, g)}.json").is_file() for g in bx.GPUS):
        bx.cmd_verdict(argparse.Namespace(model=[NEW]))
    v = judge({f"{n}_{c}": read(OUT / f"exact_{n}_{c}.json") for n in s2b.EXACT for c in ("rtx", "intel")},
              read(OUT / f"{bx.verdict_stem([NEW])}.json"), read(OUT / f"speed_{CASE['chip']}.json"), read(hl.RESULTS / f"{SENDER}_verdict.json"),
              compare(*(rates(n, hs.VISUAL, CASE["neg"], "vmaf_neg") for n in (NEW, OLD))),
              judge_content({s: {b: compare(*(rates(n, b, s) for n in (NEW, OLD))) for b in hs.BASES} for s in CASE["contents"]}) if CASE["contents"] else None)
    (OUT / "verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    for k, m in v["marks"].items():
        print(k, "PASSED" if m["passed"] else "NOT PASSED", json.dumps({a: b for a, b in m.items() if a != "passed"}))
    return 0 if v["passed"] else MISSED


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", choices=list(FILTERS), default="s3_c")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("content").add_argument("only", nargs="?", choices=["light_fix", "light"])
    for name in ("neg", "streams", "sender", "speed", "verdict"):
        sub.add_parser(name)
    for name in ("exact", "bits"):
        sub.add_parser(name).add_argument("chip", choices=["rtx", "intel"])
    args = ap.parse_args()
    choose(args.filter)
    OUT.mkdir(parents=True, exist_ok=True)
    args.out = h3.RESULTS = OUT
    if args.cmd == "speed":
        args.chip = CASE["chip"]
    return {"neg": cmd_neg, "content": cmd_content, "streams": cmd_streams, "sender": cmd_sender, "exact": cmd_exact, "bits": cmd_bits, "speed": s2b.cmd_speed,
            "verdict": cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
