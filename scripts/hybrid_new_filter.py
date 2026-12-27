"""The checks of a new filter before it becomes a shipped one (docs/PLAN_more_savings.md, "Trial C into the
project": pass marks fixed on 2026-12-27, before any of these runs).

    python scripts/hybrid_new_filter.py neg            # mark 4: VMAF NEG on camera, the new filter and the one it replaces
    python scripts/hybrid_new_filter.py streams        # the test streams with its version, from the live sender (C:/hybrid_scratch/web)
    python scripts/hybrid_new_filter.py sender         # mark 3: gate H6's test, 5 minutes beside the fixed load
    python scripts/hybrid_new_filter.py exact rtx|intel      # mark 1, in the player: streams with corrections, the new version and the old one
    python scripts/hybrid_new_filter.py bits rtx|intel       # mark 1, every level: the 52 development points (scripts/hybrid_bitexact.py)
    python scripts/hybrid_new_filter.py speed          # mark 2: 60 s of 1080p60 with corrections in the player, on the RTX
    python scripts/hybrid_new_filter.py verdict        # exit 3: a mark is missed or a check is missing

exact, bits and speed open Chrome: the screen must be on and unlocked. Nothing else may use the graphics card.
Results in outputs/p21_more_savings/trial_c; every check is run again when called again.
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

NEW, OLD = "s3_c", "pilot_fix"
OUT = ROOT / "outputs" / "p21_more_savings" / "trial_c"
NEG_POINTS = 0.3                                   # as for steps 1 and 2a: not more than this worse
MISSED = 3
CAMERA, FAST = f"new_{NEW}_camera", f"new_{NEW}_speed_1080p60"
s2b.EXACT = {"new": (f"{CAMERA}.ts", 1920, 1080), "old": s2b.EXACT["camera"]}
s2b.SPEED = {"rtx": (f"{FAST}.ts", 1920, 1080, 60)}
SENDER = f"new_{NEW}"                              # its reports lie beside gate H6's, where hybrid_live.py reads them


def read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def cmd_streams(_args) -> int:
    live = ["scripts/hybrid_live.py", "run", "--model", NEW, "--name", "new_stream", "--unpaced", "--report", s2b.WEB / "new_stream.json"]
    s2b.run(*live, "--seconds", 6, "--value", 3000, "--stream", s2b.WEB / f"{CAMERA}.264")
    s2b.run(*live, "--seconds", 62, "--fps", 60, "--value", 6000, "--stream", s2b.WEB / f"{FAST}.264")
    for name, fps in ((CAMERA, 30), (FAST, 60)):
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
        s2b.run("scripts/hybrid_live.py", "run", "--name", SENDER, "--model", NEW)
    finally:
        stop.touch()
        beside.wait(timeout=60)
        stop.unlink(missing_ok=True)
    s2b.run("scripts/hybrid_live.py", "verdict", "--name", SENDER, "--model", NEW)
    return 0 if read(hl.RESULTS / f"{SENDER}_verdict.json")["passed"] else 1


def cmd_neg(_args) -> int:
    import hybrid_savings as hs
    import hybrid_step3 as s3
    return next((r for name in (NEW, OLD) if (r := s3.score(name, hs.VISUAL))), 0)


def neg() -> dict:
    """BD-rate (%) by VMAF NEG against x264 default with its visual tuning, both filters with the sender as it ships."""
    import hybrid_savings as hs
    import hybrid_step3 as s3
    plain, rates = hs.anchors("camera1080"), {}
    for name in (NEW, OLD):
        data = read_gz(s3.score_file(name, hs.VISUAL))
        if data is None or len(data["points"]) != 4 or any(len(p) != len(hs.e.POINTS) for p in data["points"].values()):
            return {"passed": False, "complete": False}
        rates[name] = {v: hs.fair.compare(hs.fair.curve_of(plain[v][hs.VISUAL], "vmaf_neg"), hs.fair.curve_of([p["corrected"] for p in points], "vmaf_neg"),
                                          band=None)["bd_rate"] for v, points in data["points"].items()}
    return judge_neg(rates[NEW], rates[OLD])


def read_gz(path: Path) -> dict | None:
    import hybrid_v2_eval as e
    return e.read_json(path)


def judge_neg(new: dict[str, float], old: dict[str, float]) -> dict:
    mean = {k: sum(r.values()) / len(r) for k, r in (("new", new), ("old", old))}
    return {"passed": mean["new"] <= mean["old"] + NEG_POINTS, "complete": True, "new": new, "old": old, "mean": mean, "points_better": mean["old"] - mean["new"]}


def judge(exact: dict[str, dict | None], bits: dict | None, speed: dict | None, sender: dict | None, vmaf: dict) -> dict:
    """The four marks. At least half of the new stream's frames must have been filtered with a correction."""
    streams = bool(exact) and all(r is not None and r["exact"] and (k.startswith("old") or 2 * r["corrected"] >= r["frames_reference"]) for k, r in exact.items())
    marks = {"1 exact": {"passed": streams and bool(bits and bits["passed"]),
                         "in the player": {k: r and {x: r[x] for x in ("frames_reference", "corrected", "filtered", "exact")} for k, r in exact.items()},
                         "every level": bits and bits["models"][NEW]},
             "2 speed": {**(speed or {}), "passed": bool(speed and speed["passed"] and speed["corrected"])},
             "3 sender": {"passed": bool(sender and sender["passed"]), **{k: sender[k] for k in ("frames", "latency_max_s", "latency_median_s") if sender}},
             "4 VMAF NEG": vmaf}
    return {"filter": NEW, "replaces": OLD, "passed": all(m["passed"] for m in marks.values()), "marks": marks}


def cmd_verdict(_args) -> int:
    bx.RESULTS = OUT
    if all((OUT / f"web_{bx.name(NEW, g)}.json").is_file() for g in bx.GPUS):
        bx.cmd_verdict(argparse.Namespace(model=[NEW]))
    v = judge({f"{n}_{c}": read(OUT / f"exact_{n}_{c}.json") for n in s2b.EXACT for c in ("rtx", "intel")},
              read(OUT / f"{bx.verdict_stem([NEW])}.json"), read(OUT / "speed_rtx.json"), read(hl.RESULTS / f"{SENDER}_verdict.json"), neg())
    (OUT / "verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    for k, m in v["marks"].items():
        print(k, "PASSED" if m["passed"] else "NOT PASSED", json.dumps({a: b for a, b in m.items() if a != "passed"}))
    return 0 if v["passed"] else MISSED


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("neg", "streams", "sender", "speed", "verdict"):
        sub.add_parser(name)
    for name in ("exact", "bits"):
        sub.add_parser(name).add_argument("chip", choices=["rtx", "intel"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    args.out = h3.RESULTS = OUT
    if args.cmd == "speed":
        args.chip = "rtx"
    return {"neg": cmd_neg, "streams": cmd_streams, "sender": cmd_sender, "exact": cmd_exact, "bits": cmd_bits, "speed": s2b.cmd_speed,
            "verdict": cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
