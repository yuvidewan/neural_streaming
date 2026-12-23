"""Gate H3 rerun (docs/PLAN_hybrid.md, decision 2c): the phase-2 integer filters with the player's
rules, same bars and protocol as the phase-1 run.

    python scripts/hybrid_h3.py urls                 # the six bench pages of the run
    python scripts/hybrid_h3.py rtx                  # the RTX runs in Chrome, one after another
    python scripts/hybrid_h3.py verdict              # read the runs, write h3_rerun_verdict.*
    python scripts/hybrid_h3.py rtx --name h3r_1080p_rtx_pilot_fix --name h3r_1080p_rtx_pilot_fix_unpaced
    python scripts/hybrid_h3.py candidate            # pilot_fix next to the pilot: h3_pilot_fix.*
    python scripts/hybrid_h3.py candidate --model full_fix   # next to shipped full v2: h3_full_fix.*

The bench server (web/hybrid/serve.py --results outputs/p20_hybrid_phase3) must be running.
The Intel runs are made in the Claude app's browser, which offers only the Intel GPU on this
laptop; the RTX runs in Chrome with its own profile and the high-performance GPU.

Protocol (as in phase 1, amendment 1a and its addendum): the four development videos looped for
60 s (h3_720p.264 / h3_1080p.264, x264 low-delay CRF 30), level 6, frames shown 100 ms after they
arrive (3 frame times at 30 frames/s, 6 at 60), up to 2 frames in flight; a frame is dropped if
its filtered picture is not ready by then. New in the rerun: model=auto (decision 2a: the light
filter for decoded pictures of 720 lines or less, the full filter above) and decoder=probe
(decision 2b). Bars: 720p at 30 frames/s with under 1% dropped on the Intel GPU; 1080p at 60
with under 1% dropped on the RTX 5060. The pilot's integer filter (the camera filter kept on
2026-12-16, the same shape as full v2) is run at 1080p on the RTX too and reported, not gated.
A candidate replacing a kept filter (pilot_fix for the pilot, decision of 2026-12-21; full_fix for
full v2, decision of 2026-12-22) is run the same way and reported next to it; the gate's runs and
verdict are untouched. Both candidates are shipped since 2026-12-23; the gate's runs (model=auto)
still name the filters it was judged with.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "p20_hybrid_phase3"
WEB = ROOT / "web" / "hybrid"
SCRATCH = Path("C:/hybrid_scratch/web")
SERVER = "http://127.0.0.1:8765/hybrid/bench.html"
CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
CHROME_PROFILE = Path("C:/hybrid_scratch/chrome_profile")
CHROME_FLAGS = ["--force-high-performance-gpu", "--disable-background-timer-throttling",
                "--no-first-run", "--no-default-browser-check"]
DROP_BAR_PCT = 1.0
DELAY_MS = 100

# name -> (stream size, frames/s, model folder or "auto", GPU, gated)
RUNS: dict[str, dict[str, Any]] = {
    "h3r_720p_intel": {"size": "720p", "fps": 30, "model": "auto", "gpu": "intel", "paced": True},
    "h3r_720p_intel_unpaced": {"size": "720p", "fps": 30, "model": "auto", "gpu": "intel",
                               "paced": False},
    "h3r_1080p_rtx": {"size": "1080p", "fps": 60, "model": "auto", "gpu": "nvidia", "paced": True},
    "h3r_1080p_rtx_unpaced": {"size": "1080p", "fps": 60, "model": "auto", "gpu": "nvidia",
                              "paced": False},
    "h3r_1080p_rtx_pilot": {"size": "1080p", "fps": 60, "model": "model", "gpu": "nvidia",
                            "paced": True},
    "h3r_1080p_rtx_pilot_unpaced": {"size": "1080p", "fps": 60, "model": "model", "gpu": "nvidia",
                                    "paced": False},
}
GATED = {"intel": "h3r_720p_intel", "rtx": "h3r_1080p_rtx"}
# candidates, reported next to the kept filter they would replace and never gated (pilot_fix:
# decision of 2026-12-21; full_fix: decision of 2026-12-22)
CANDIDATE_RUNS: dict[str, dict[str, Any]] = {
    "h3r_1080p_rtx_pilot_fix": {"size": "1080p", "fps": 60, "model": "model_pilot_fix",
                                "gpu": "nvidia", "paced": True},
    "h3r_1080p_rtx_pilot_fix_unpaced": {"size": "1080p", "fps": 60, "model": "model_pilot_fix",
                                        "gpu": "nvidia", "paced": False},
    "h3r_1080p_rtx_full_fix": {"size": "1080p", "fps": 60, "model": "model_full_fix",
                               "gpu": "nvidia", "paced": True},
    "h3r_1080p_rtx_full_fix_unpaced": {"size": "1080p", "fps": 60, "model": "model_full_fix",
                                       "gpu": "nvidia", "paced": False},
}
ALL_RUNS = {**RUNS, **CANDIDATE_RUNS}
# candidate -> (the kept filter it would replace, the runs reported: that filter's, then its own)
CANDIDATE_REPORT: dict[str, tuple[str, list[str]]] = {
    "pilot_fix": ("the shipped pilot", ["h3r_1080p_rtx_pilot", "h3r_1080p_rtx_pilot_unpaced",
                                        "h3r_1080p_rtx_pilot_fix", "h3r_1080p_rtx_pilot_fix_unpaced"]),
    "full_fix": ("shipped full v2", ["h3r_1080p_rtx", "h3r_1080p_rtx_unpaced",
                                     "h3r_1080p_rtx_full_fix", "h3r_1080p_rtx_full_fix_unpaced"]),
}


def url(name: str) -> str:
    r = ALL_RUNS[name]
    delay = DELAY_MS * r["fps"] // 1000                    # 3 frames at 30/s, 6 at 60/s
    return (f"{SERVER}?mode=speed&stream=/scratch/h3_{r['size']}.264&seconds=60"
            f"&paced={int(r['paced'])}&fps={r['fps']}&delay={delay}&inflight=2&level=6"
            f"&model={r['model']}&decoder=probe&name={name}")


def expected(folders: tuple[str, ...] = ("model_light", "model_full", "model")) -> dict[str, Any]:
    streams = json.loads((SCRATCH / "h3_streams.json").read_text(encoding="utf-8"))
    sha = {m: json.loads((WEB / m / "filter.json").read_text(encoding="utf-8"))["sha256"]
           for m in folders}
    return {"streams": {k: v["sha256"] for k, v in streams.items()},
            "sizes": {k: v["size"] for k, v in streams.items()}, "models": sha}


def check_run(name: str, run: dict[str, Any] | None, exp: dict[str, Any]) -> list[str]:
    """Reasons a run is not valid under the protocol (empty: valid)."""
    if run is None:
        return ["missing"]
    if "error" in run:
        return [f"page error: {run['error']}"]
    r = ALL_RUNS[name]
    bad = []
    fps = r["fps"]
    want_model = (exp["models"]["model_light"] if r["size"] == "720p" else exp["models"]["model_full"]) \
        if r["model"] == "auto" else exp["models"].get(r["model"])
    checks = [
        (run.get("paced") == r["paced"], "paced setting"),
        (run.get("fps") == fps and run.get("seconds") == 60, "frames/s or seconds"),
        (run.get("level") == 6, "level"),
        (run.get("delay_frames", 0) * 1000 / fps == DELAY_MS and run.get("inflight") == 2,
         "display delay or frames in flight"),
        (run.get("size") == exp["sizes"][r["size"]], "picture size"),
        (run.get("stream", {}).get("sha256") == exp["streams"][r["size"]], "stream bytes"),
        (want_model is not None and run.get("model", {}).get("sha256") == want_model, "model"),
        (r["model"] != "auto" or str(run.get("model", {}).get("rule", "")).startswith("auto"),
         "model rule"),
        (run.get("decoder", {}).get("rule") == "probe", "decoder rule"),
        (str(run.get("gpu", {}).get("vendor", "")).lower() == r["gpu"], "GPU"),
        (run.get("visible_at_start") is True and run.get("hidden_during_run") is False,
         "page hidden during the run"),
    ]
    if r["paced"]:
        checks.append((run.get("frames") == 60 * fps, "frame count"))
    bad += [why for ok, why in checks if not ok]
    return bad


def summary(run: dict[str, Any]) -> dict[str, Any]:
    keys = ("gpu", "size", "decoded_size", "format", "fps", "frames", "dropped", "dropped_pct",
            "throughput_fps", "latency_median_ms", "latency_p95_ms", "latency_max_ms",
            "delay_frames", "inflight", "model", "decoder", "stream", "user_agent")
    return {k: run.get(k) for k in keys}


def row_of(name: str, run: dict[str, Any] | None, exp: dict[str, Any]) -> dict[str, Any]:
    problems = check_run(name, run, exp)
    row = {"valid": not problems, "problems": problems}
    if run is not None and "error" not in run:
        row.update(summary(run))
    if ALL_RUNS[name]["paced"] and not problems:
        row["passed"] = run["dropped_pct"] < DROP_BAR_PCT
    return row


def verdict(runs: dict[str, dict[str, Any] | None], exp: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"bar": "720p >= 30 frames/s with < 1% dropped over 60 s on the Intel GPU "
                                  "(light filter); 1080p >= 60 frames/s, same rule, on the RTX 5060 "
                                  "(full filter); 100 ms display delay, model and decoder rules",
                           "display_delay_ms": DELAY_MS, "expected": exp, "runs": {}}
    for name in RUNS:
        out["runs"][name] = row_of(name, runs.get(name), exp)
    gates = {}
    for gpu, name in GATED.items():
        row = out["runs"][name]
        gates[gpu] = None if not row["valid"] else row["passed"]
    out["gates"] = gates
    out["complete"] = all(v is not None for v in gates.values())
    out["passed"] = out["complete"] and all(gates.values())
    return out


def candidate(runs: dict[str, dict[str, Any] | None], exp: dict[str, Any],
              model: str = "pilot_fix") -> dict[str, Any]:
    """A candidate's 1080p RTX runs next to those of the kept filter it would replace (from the
    H3 rerun): reported with the protocol's validity checks and the 1% dropped rule, never gated."""
    kept, names = CANDIDATE_REPORT[model]
    rows = {name: row_of(name, runs.get(name), exp) for name in names}
    return {"note": f"reported, not gated: {kept} and {model} at 1080p 60 frames/s on the RTX, "
                    "H3's protocol", "display_delay_ms": DELAY_MS, "expected": exp, "runs": rows,
            "complete": all(r["valid"] for r in rows.values())}


def text(v: dict[str, Any], title: str | None = None) -> str:
    if title is None:
        state = "PASSED" if v["passed"] else ("FAILED" if v["complete"] else "INCOMPLETE")
        title = f"GATE H3 RERUN (speed, decision 2c): {state}"
    lines = [title]
    for name, row in v["runs"].items():
        if not row["valid"]:
            lines.append(f"  {name}: not valid ({', '.join(row['problems'])})")
            continue
        m = row["model"]
        d = row["decoder"]
        pick = d.get("pick", "?").replace("prefer-", "")
        part = (f"{row['frames']} frames, {row['dropped']} dropped ({row['dropped_pct']:.2f}%), "
                f"median latency {row['latency_median_ms']:.1f} ms" if ALL_RUNS[name]["paced"]
                else f"unpaced {row['throughput_fps']:.1f} frames/s")
        verdict_txt = ("  -> " + ("PASS" if row["passed"] else "FAIL")) if "passed" in row else ""
        gated = "" if name in GATED.values() else ("  (reported)" if ALL_RUNS[name]["paced"] else "")
        lines.append(f"  {name}: {row['gpu'].get('vendor')} {row['gpu'].get('architecture')}, "
                     f"{row['size'][0]}x{row['size'][1]}@{row['fps']}, {m['channels']}-ch "
                     f"{m['folder']} ({m['sha256'][:12]}), {pick} decode: {part}{verdict_txt}{gated}")
    return "\n".join(lines) + "\n"


def load_runs(names=None) -> dict[str, dict[str, Any] | None]:
    out = {}
    for name in (names or RUNS):
        p = RESULTS / f"web_{name}.json"
        out[name] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    return out


def cmd_urls(_args) -> int:
    for name in ALL_RUNS:
        print(f"{name}: {url(name)}")
    return 0


def run_chrome(name: str, timeout: float, page: str | None = None, flags: tuple[str, ...] = ()) -> bool:
    """One bench page in Chrome on the RTX: start Chrome with its own profile, wait for the page
    to post its result (web_<name>.json), close that Chrome (its whole process tree) again.
    `page` defaults to the H3 run of that name; `flags` are extra Chrome flags."""
    result = RESULTS / f"web_{name}.json"
    start = time.time()
    proc = subprocess.Popen([str(CHROME), f"--user-data-dir={CHROME_PROFILE}", *CHROME_FLAGS, *flags,
                             "--new-window", page or url(name)])
    try:
        while time.time() - start < timeout:
            if result.is_file() and result.stat().st_mtime > start:
                time.sleep(2)
                return True
            time.sleep(2)
        return False
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        time.sleep(5)


def cmd_rtx(args) -> int:
    names = args.name or [n for n, r in RUNS.items() if r["gpu"] == "nvidia"]
    for name in names:
        print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)
        if not run_chrome(name, args.timeout):
            print(f"  no result from {name} within {args.timeout:.0f} s", flush=True)
            return 1
    return 0


def cmd_verdict(args) -> int:
    v = verdict(load_runs(), expected())
    (RESULTS / "h3_rerun_verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    t = text(v)
    (RESULTS / "h3_rerun_verdict.txt").write_text(t, encoding="utf-8")
    print(t, end="")
    return 0


def cmd_candidate(args) -> int:
    model = args.model
    kept, names = CANDIDATE_REPORT[model]
    v = candidate(load_runs(names), expected(("model_light", "model_full", "model", f"model_{model}")),
                  model)
    (RESULTS / f"h3_{model}.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    t = text(v, f"{model.upper()} AT H3's PROTOCOL (1080p60 on the RTX, reported next to {kept}, "
                f"not gated){'' if v['complete'] else ': INCOMPLETE'}")
    (RESULTS / f"h3_{model}.txt").write_text(t, encoding="utf-8")
    print(t, end="")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("urls").set_defaults(func=cmd_urls)
    p = sub.add_parser("rtx")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--name", choices=[n for n, r in ALL_RUNS.items() if r["gpu"] == "nvidia"],
                   action="append", help="default: the gate's RTX runs")
    p.set_defaults(func=cmd_rtx)
    sub.add_parser("verdict").set_defaults(func=cmd_verdict)
    p = sub.add_parser("candidate")
    p.add_argument("--model", choices=list(CANDIDATE_REPORT), default="pilot_fix")
    p.set_defaults(func=cmd_candidate)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
