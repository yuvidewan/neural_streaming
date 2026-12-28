"""Gate S4 (docs/PLAN_more_savings.md, step 4): every filter that ships, with the sender as it ships, against
gate H4's bars on the development sets. Rules: the plan's last section, fixed before the run.

    python scripts/hybrid_s4.py repeat     # one point of every score that is used again must come out the same
    python scripts/hybrid_s4.py score      # the scores that are missing (goes on after a stop)
    python scripts/hybrid_s4.py verdict    # exit 3: a bar was missed
    python scripts/hybrid_s4.py freeze     # only after a passed verdict: configs/hybrid_frozen.json

Scores are kept with step 3's (outputs/p21_more_savings/step3/scores), the rest in outputs/p21_more_savings/s4."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_step3 as s3  # noqa: E402

ROOT = s3.ROOT
OUT = ROOT / "outputs" / "p21_more_savings" / "s4"
FROZEN = ROOT / "configs" / "hybrid_frozen.json"
BASES = ("x264_lowdelay", *s3.OTHERS)
VISUAL = "x264_default_visual"
# what ships (tests/test_hybrid_s4.py holds it to SHIPPED and SMALL of hybrid_live.py)
FILTERS = {"camera1080": "s3_c", "cut": "s3_c", "screen": "full_fix", "anim": "full_fix",
           "camera720": "light_fix", "camera480": "light_fix", "screen720": "light_fix", "anim720": "light_fix"}
# gate H4's bars, unchanged
CAMERA = {"x264_lowdelay": -8.0, "x264_default": -5.0, "x264_veryfast_lowdelay": -5.0, "nvenc_lowlatency": -5.0, "qsv_lowdelay": -3.0}
CONTENT_MEAN, CONTENT_CLIP = -3.0, 0.0       # screen and animation, on the four bases below
CONTENT_BASES = BASES[:4]                    # Quick Sync is reported, as in gate H4
LIGHT_MEAN, LIGHT_CLIP = -4.0, -1.0          # 720p and 480p together, x264 low-delay
VMAF_MEAN = 0.0
REPEAT_VALUE = 32

NEEDED = [*((s, b) for s in ("camera1080", "screen", "anim", "camera720", "camera480", "screen720", "anim720") for b in BASES),
          ("camera1080", VISUAL), ("camera720", VISUAL), ("cut", BASES[0]), ("cut", BASES[1])]
NEW = [(s, b) for b in BASES for s in ("screen", "anim")] + [("cut", BASES[0]), ("cut", BASES[1])]     # not measured before


def write(name: str, data) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1), encoding="utf-8")


def same(a: dict, b: dict) -> bool:
    """Two scores of one point: the same bytes, choices and corrections, and the same quality."""
    return a["value"] == b["value"] and a["bytes"] == b["bytes"] and a["sent"] == [list(x) for x in b["sent"]] and all(
        a[arm]["state"] == b[arm]["state"] and a[arm]["side_bytes"] == b[arm]["side_bytes"]
        and all(abs(a[arm][k] - b[arm][k]) < 1e-6 for k in ("bpp", "psnr_yuv", "vmaf_neg") if k in a[arm]) for arm in ("sticky", "corrected"))


def cmd_repeat() -> int:
    import hybrid_savings as hs
    rows = {}
    for set_name, base in (x for x in NEEDED if x not in NEW):
        model, clip = FILTERS[set_name], hs.e.videos(set_name)[-1].name
        path = OUT / f"repeat_{model}_{base}_{set_name}.json"
        path.unlink(missing_ok=True)
        code = subprocess.run([sys.executable, "-W", "ignore", "-u", "scripts/hybrid_savings.py", "score", "--model", model, "--set", set_name, "--base", base,
                               "--video", clip, "--values", str(REPEAT_VALUE), "--out", str(path)], cwd=ROOT).returncode
        if code:
            return code
        old = next(p for p in hs.e.read_json(s3.score_file(model, base, set_name))["points"][clip] if p["value"] == REPEAT_VALUE)
        rows[f"{set_name}/{base}"] = {"clip": clip, "same": same(old, hs.e.read_json(path)["points"][clip][0])}
        path.unlink()
        print(set_name, base, rows[f"{set_name}/{base}"], flush=True)
    ok = all(r["same"] for r in rows.values())
    write("repeat.json", {"passed": ok, "value": REPEAT_VALUE, "points": rows})
    print("REPEATED SCORES", "ALL THE SAME" if ok else "DIFFER", len(rows))
    return 0 if ok else 1


def cmd_score() -> int:
    return next((r for s, b in NEW if (r := s3.score(FILTERS[s], b, s))), 0)


def rates(set_name: str, base: str, arm: str = "corrected") -> dict[str, float] | None:
    """BD-rate (%) of each clip against the same encoder without a filter; None until all points are there."""
    import hybrid_savings as hs
    metric = "vmaf_neg" if base == VISUAL else "psnr_yuv"
    data, plain = hs.e.read_json(s3.score_file(FILTERS[set_name], base, set_name)), hs.anchors(set_name)
    if data is None or set(data["points"]) != set(plain) or any([p["value"] for p in x] != list(hs.e.POINTS) for x in data["points"].values()):
        return None
    return {v: hs.fair.compare(hs.fair.curve_of(plain[v][base], metric), hs.fair.curve_of([p[arm] for p in points], metric), band=None)["bd_rate"]
            for v, points in data["points"].items()}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def judge(results: dict[str, dict[str, float] | None], checks: dict[str, bool]) -> dict:
    """`results`: "set/base" -> clip -> BD-rate; `checks`: what has to be true besides the bars."""
    bars = {f"camera1080/{b}": (bar, None) for b, bar in CAMERA.items()}
    bars |= {f"{s}/{b}": (CONTENT_MEAN, CONTENT_CLIP) for s in ("screen", "anim") for b in CONTENT_BASES}
    bars |= {"light": (LIGHT_MEAN, LIGHT_CLIP), f"camera1080/{VISUAL}": (VMAF_MEAN, None)}
    light = [results.get(f"{s}/{BASES[0]}") for s in ("camera720", "camera480")]
    rows = {**results, "light": None if None in light else {f"{n}/{v}": r for n, x in zip(("720p", "480p"), light) for v, r in x.items()}}
    table = {}
    for key, per in rows.items():
        bar = bars.get(key)
        row = {"bar_mean": bar and bar[0], "bar_clip": bar and bar[1], "counts": bar is not None, "complete": per is not None}
        if per is not None:
            row |= {"mean": mean(per.values()), "worst": max(per.values()), "per_clip": per}
            if bar:
                row["passed"] = row["mean"] <= bar[0] and (bar[1] is None or row["worst"] <= bar[1])
        table[key] = row
    missing = [k for k in (*bars, *(f"{s}/{b}" for s, b in NEEDED)) if not table.get(k, {}).get("complete")]
    losses = {f"{k}/{v}": r for k, per in results.items() if per for v, r in per.items() if r >= 0}
    failed = [k for k in bars if table.get(k, {}).get("passed") is False] + [k for k, ok in checks.items() if not ok]
    return {"complete": not missing, "passed": not missing and not failed, "failed": failed, "missing": sorted(set(missing)), "checks": checks,
            "results_counted": sum(len(p) for p in results.values() if p), "losses": losses, "table": table}


def cmd_verdict() -> int:
    marks = {n: {m.lstrip("1234 "): x for m, x in (s3.read(OUT.parent / folder / "verdict.json") or {"marks": {}})["marks"].items()}     # trial C's are numbered
             for n, folder in (("s3_c", "trial_c"), ("light_fix", "light_fix"))}
    checks = {f"{n}: {m}": bool(marks[n].get(m, {}).get("passed")) for n in marks for m in ("exact", "speed", "sender")}
    checks["repeated scores are the same"] = bool((s3.read(OUT / "repeat.json") or {}).get("passed"))
    v = judge({f"{s}/{b}": rates(s, b) for s, b in NEEDED}, checks)
    v["without_corrections"] = {f"{s}/{b}": x and mean(x.values()) for s, b in NEEDED for x in [rates(s, b, "sticky")]}
    write("verdict.json", v)
    lines = [f"GATE S4: {'PASSED' if v['passed'] else 'NOT COMPLETE: ' + ', '.join(v['missing']) if not v['complete'] else 'FAILED: ' + ', '.join(v['failed'])}"]
    for k, r in v["table"].items():
        if r["complete"]:
            bar = "reported" if not r["counts"] else f"bar {r['bar_mean']:+.0f}%" + ("" if r["bar_clip"] is None else f", clips {r['bar_clip']:+.0f}%") + ("  PASS" if r["passed"] else "  FAIL")
            alone = v["without_corrections"].get(k)
            lines.append(f"  {k:38} mean {r['mean']:+7.2f}%  worst {r['worst']:+6.2f}%  " + (f"without corrections {alone:+7.2f}%  " if alone is not None else " " * 30) + bar)
    lines += [f"  {k}: {'yes' if ok else 'NO'}" for k, ok in checks.items()]
    lines.append(f"  clips that lose: {len(v['losses'])} of {v['results_counted']} results {v['losses'] or ''}")
    text = "\n".join(lines)
    print(text)
    (OUT / "verdict.txt").write_text(text + "\n", encoding="utf-8")
    return 0 if v["passed"] else s3.MISSED


def frozen_files() -> list[str]:
    names = sorted(set(FILTERS.values()))
    maps = [p.relative_to(ROOT).as_posix() for n in names for p in sorted((ROOT / "configs").glob(f"hybrid_v2_map_{n}_*.json"))]
    return [*(f"web/hybrid/model_{n}/{f}" for n in names for f in ("filter.bin", "filter.json")), *maps,
            *(f"configs/hybrid_correction_{n}.json" for n in names), "src/nvc/hybrid/sender.py", "src/nvc/hybrid/correction.py"]


def fingerprint(name: str) -> str:
    """SHA-256; text files with Unix line ends, so that every checkout gives the same."""
    raw = (ROOT / name).read_bytes()
    return hashlib.sha256(raw if name.endswith(".bin") else raw.replace(b"\r\n", b"\n")).hexdigest()


def cmd_freeze() -> int:
    if not (s3.read(OUT / "verdict.json") or {}).get("passed"):
        print("gate S4 has not passed: nothing is frozen")
        return 1
    FROZEN.write_text(json.dumps({"_comment": "docs/PLAN_more_savings.md, step 4: the filters and the sender's rules for the final test. A change needs the user's yes and gate S4 again.",
                                  "filters": {"camera above 720 lines": "s3_c", "screen and animation above 720 lines": "full_fix", "720 lines or less": "light_fix"},
                                  "sha256": {n: fingerprint(n) for n in frozen_files()}}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(FROZEN, len(frozen_files()), "files")
    return 0


if __name__ == "__main__":
    raise SystemExit({"repeat": cmd_repeat, "score": cmd_score, "verdict": cmd_verdict, "freeze": cmd_freeze}[sys.argv[1]]())
