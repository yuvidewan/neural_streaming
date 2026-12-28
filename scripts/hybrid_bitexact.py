"""Bit-exactness of the kept filters on both GPUs (docs/PLAN_hybrid.md, amendment 1b: "checked
again for every phase-2 model on both GPUs: the 52 development points at 1080p for full and
temporal v2, and the 720p points for light v2"; phase 3, decision of 2026-12-16).

    python scripts/hybrid_bitexact.py pages                  # the three verify pages
    python scripts/hybrid_bitexact.py rtx                    # the three pages in Chrome on the RTX
    python scripts/hybrid_bitexact.py reference --gpu intel  # exact integer reference (CUDA) vs a GPU
    python scripts/hybrid_bitexact.py verdict                # bitexact_verdict.json / .txt
    python scripts/hybrid_bitexact.py rtx --model pilot_fix  # a candidate, checked the same way
    python scripts/hybrid_bitexact.py verdict --model pilot_fix   # bitexact_verdict_pilot_fix.*

Kept models (decision of 2026-12-16): the pilot's integer filter (camera, above 720 lines),
full v2 (screen and animation, above 720 lines), light v2 (720 lines or less). Each page decodes
the 52 development points (x264 low-delay, CRF 20-44, 96 frames each, 4,992 frames), filters
frame f at level f % 15 and posts the SHA-256 of every decoded and every filtered frame.
`reference` runs `hybrid.py verify-web`, which decodes the same streams with ffmpeg and runs the
exact integer reference. Bar: on both GPUs, every decoded frame equals ffmpeg's and every
filtered frame equals the reference (0 mismatches of 4,992, per model), and the two GPUs' hashes
are identical frame by frame. The Intel pages run in the Claude app's browser (Intel only); the
RTX pages in Chrome with the high-performance GPU (scripts/hybrid_h3.py's launcher). The bench
server (web/hybrid/serve.py --results outputs/p20_hybrid_phase3) must be running.

Candidates (not kept models) are checked the same way, with the same bar, before the user decides
on them: pilot_fix, the pilot fine-tuned with the calibration fix (decision of 2026-12-21), and
full_fix, full v2 trained again with it (decision of 2026-12-22). Both passed and are shipped
since 2026-12-23 in place of the pilot and full v2; s3_c, trial C of docs/PLAN_more_savings.md, was
checked by scripts/hybrid_new_filter.py and ships since 2026-12-28 in place of pilot_fix; light_fix, light v2
trained again, was checked there too and ships since 2026-12-29 in place of light v2; the kept models' verdict of 2026-12-17 and
its names stay as they were.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_h3 as h3  # noqa: E402

ROOT = h3.ROOT
RESULTS = h3.RESULTS
SCRATCH = h3.SCRATCH
FRAMES = 4992
MODELS: dict[str, dict[str, Any]] = {
    "pilot": {"folder": "model", "tables": "C:/hybrid_scratch/h2_int/int_tables.npz",
              "list": "verify_all.json", "streams": "dev_streams", "size": (1920, 1080)},
    "full": {"folder": "model_full", "tables": "C:/hybrid_scratch/v2_full/int_tables.npz",
             "list": "verify_all.json", "streams": "dev_streams", "size": (1920, 1080)},
    "light": {"folder": "model_light", "tables": "C:/hybrid_scratch/v2_light/int_tables.npz",
              "list": "verify_all_720p.json", "streams": "dev_streams_720p", "size": (1280, 720)},
}
# not kept models; the same check, named with --model (decisions of 2026-12-21, 2026-12-22, 2026-12-27 and 2026-12-28)
CANDIDATES: dict[str, dict[str, Any]] = {
    "pilot_fix": {"folder": "model_pilot_fix", "tables": "C:/hybrid_scratch/h2_fix/int_tables.npz",
                  "list": "verify_all.json", "streams": "dev_streams", "size": (1920, 1080)},
    "full_fix": {"folder": "model_full_fix", "tables": "C:/hybrid_scratch/v2_full_fix/int_tables.npz",
                 "list": "verify_all.json", "streams": "dev_streams", "size": (1920, 1080)},
    "s3_c": {"folder": "model_s3_c", "tables": "C:/hybrid_scratch/s3_c/int_tables.npz",
             "list": "verify_all.json", "streams": "dev_streams", "size": (1920, 1080)},
    "light_fix": {"folder": "model_light_fix", "tables": "C:/hybrid_scratch/v2_light_fix/int_tables.npz",
                  "list": "verify_all_720p.json", "streams": "dev_streams_720p", "size": (1280, 720)},
}
ALL = {**MODELS, **CANDIDATES}
GPUS = {"intel": "intel", "rtx": "nvidia"}


def name(model: str, gpu: str) -> str:
    return f"bx_{model}_{gpu}"


def page(model: str, gpu: str) -> str:
    m = ALL[model]
    return f"{h3.SERVER}?mode=verify&model={m['folder']}&list=/scratch/{m['list']}&name={name(model, gpu)}"


def report_path(model: str, gpu: str) -> Path:
    return RESULTS / f"bitexact_{model}_{gpu}.json"


def cmd_pages(_args) -> int:
    for model in ALL:
        for gpu in GPUS:
            print(f"{name(model, gpu)}: {page(model, gpu)}")
    return 0


def cmd_rtx(args) -> int:
    for model in (args.model or list(MODELS)):
        print(f"[{time.strftime('%H:%M:%S')}] {name(model, 'rtx')}", flush=True)
        if not h3.run_chrome(name(model, "rtx"), args.timeout, page(model, "rtx")):
            print(f"  no result within {args.timeout:.0f} s", flush=True)
            return 1
    return 0


def cmd_reference(args) -> int:
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    for model in (args.model or list(MODELS)):
        m = ALL[model]
        web = RESULTS / f"web_{name(model, args.gpu)}.json"
        if not web.is_file():
            print(f"{model}: no browser result {web.name}", flush=True)
            return 1
        print(f"[{time.strftime('%H:%M:%S')}] reference for {model} on {args.gpu}", flush=True)
        cmd = [str(py), "-u", str(ROOT / "scripts" / "hybrid.py"), "verify-web", "--results", str(web),
               "--tables", m["tables"], "--streams", str(SCRATCH / m["streams"]),
               "--width", str(m["size"][0]), "--height", str(m["size"][1]),
               "--device", args.device, "--out", str(report_path(model, args.gpu))]
        if subprocess.run(cmd).returncode:
            return 1
    return 0


def expected_models(models: list[str] | None = None) -> dict[str, str]:
    return {model: json.loads((h3.WEB / ALL[model]["folder"] / "filter.json").read_text(encoding="utf-8"))["sha256"]
            for model in (models or list(MODELS))}


def judge(webs: dict[tuple[str, str], dict | None], reports: dict[tuple[str, str], dict | None],
          sha: dict[str, str], models: list[str] | None = None) -> dict[str, Any]:
    """webs / reports keyed by (model, gpu); models: the kept models unless named."""
    models = list(models or MODELS)
    kept = models == list(MODELS)
    out: dict[str, Any] = {"what": "THE KEPT FILTERS" if kept else ", ".join(models),
                           "bar": "per model, on the Intel GPU and the RTX: every one of the "
                                  f"{FRAMES} decoded frames equals ffmpeg's and every filtered frame "
                                  "equals the exact integer reference; the two GPUs' hashes identical",
                           "models": {}}
    for model in models:
        row: dict[str, Any] = {"problems": []}
        for gpu, vendor in GPUS.items():
            web, rep = webs.get((model, gpu)), reports.get((model, gpu))
            if web is None or rep is None:
                row["problems"].append(f"{gpu}: {'browser result' if web is None else 'reference report'} missing")
                continue
            if web.get("model", {}).get("sha256") != sha[model]:
                row["problems"].append(f"{gpu}: wrong model")
            if str(web.get("gpu", {}).get("vendor", "")).lower() != vendor:
                row["problems"].append(f"{gpu}: ran on {web.get('gpu', {}).get('vendor')}")
            row[gpu] = {k: rep.get(k) for k in ("frames", "decode_mismatch", "filter_mismatch", "bit_exact")}
            row[gpu]["gpu"] = web.get("gpu")
            if rep.get("frames") != FRAMES:
                row["problems"].append(f"{gpu}: {rep.get('frames')} frames, not {FRAMES}")
        a, b = webs.get((model, "intel")), webs.get((model, "rtx"))
        if a is not None and b is not None:
            differ = sum(1 for k in set(a["streams"]) | set(b["streams"])
                         for ra, rb in zip(a["streams"].get(k, []), b["streams"].get(k, []))
                         if ra != rb)
            differ += sum(abs(len(a["streams"].get(k, [])) - len(b["streams"].get(k, [])))
                          for k in set(a["streams"]) | set(b["streams"]))
            row["intel_vs_rtx_frames_differ"] = differ
        complete = not row["problems"] and "intel_vs_rtx_frames_differ" in row
        row["complete"] = complete
        if complete:
            row["passed"] = (all(row[g]["bit_exact"] for g in GPUS)
                             and row["intel_vs_rtx_frames_differ"] == 0)
        out["models"][model] = row
    out["complete"] = all(r["complete"] for r in out["models"].values())
    out["passed"] = out["complete"] and all(r["passed"] for r in out["models"].values())
    return out


def text(v: dict[str, Any]) -> str:
    state = "PASSED" if v["passed"] else ("FAILED" if v["complete"] else "INCOMPLETE")
    lines = [f"BIT-EXACTNESS OF {v.get('what', 'THE KEPT FILTERS')} (both GPUs): {state}"]
    for model, row in v["models"].items():
        if not row["complete"]:
            lines.append(f"  {model}: incomplete ({'; '.join(row['problems']) or 'GPU comparison missing'})")
            continue
        parts = [f"{g} {row[g]['frames']} frames, decode mismatches {row[g]['decode_mismatch']}, "
                 f"filter mismatches {row[g]['filter_mismatch']}" for g in GPUS]
        lines.append(f"  {model}: {'; '.join(parts)}; Intel vs RTX frames differing "
                     f"{row['intel_vs_rtx_frames_differ']}  -> {'PASS' if row['passed'] else 'FAIL'}")
    return "\n".join(lines) + "\n"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def verdict_stem(models: list[str]) -> str:
    return "bitexact_verdict" if models == list(MODELS) else "bitexact_verdict_" + "_".join(models)


def cmd_verdict(args) -> int:
    models = args.model or list(MODELS)
    webs = {(m, g): load(RESULTS / f"web_{name(m, g)}.json") for m in models for g in GPUS}
    reports = {(m, g): load(report_path(m, g)) for m in models for g in GPUS}
    v = judge(webs, reports, expected_models(models), models)
    stem = verdict_stem(models)
    (RESULTS / f"{stem}.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    t = text(v)
    (RESULTS / f"{stem}.txt").write_text(t, encoding="utf-8")
    print(t, end="")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pages").set_defaults(func=cmd_pages)
    p = sub.add_parser("rtx")
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--model", choices=list(ALL), action="append", help="default: the kept models")
    p.set_defaults(func=cmd_rtx)
    p = sub.add_parser("reference")
    p.add_argument("--gpu", choices=list(GPUS), required=True)
    p.add_argument("--model", choices=list(ALL), action="append", help="default: the kept models")
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_reference)
    p = sub.add_parser("verdict")
    p.add_argument("--model", choices=list(ALL), action="append", help="default: the kept models")
    p.set_defaults(func=cmd_verdict)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
