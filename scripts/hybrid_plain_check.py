"""The normal picture when the filter cannot run (docs/PLAN_hybrid.md, 2026-12-24): judge what the
player reported (player.html with &check=1, live with &beeps=1) by the plan's checks.

    python scripts/hybrid_plain_check.py --out <report.json> <web_NAME.json> [...]

For each report: why there was no filter; every frame drawn and drawn on time (a frame drawn more than
33 ms after it was due counts as late; when the device was lost, those and the frames given to the
dead device may add up to 0.5 s, and the plain picture must be there 0.5 s after the loss); how far the plain canvas was from the decoded frame (BT.709, and BT.601 as
the control that must fail), and picture and sound together.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COLOUR_BAR = 1.5                 # mean difference of 8x8 block averages, of 255
LATE_MS = 33.4                   # one frame at 30 frames/s
LATE_SHARE, NEAR_MS, NEAR_SHARE, LOST_S = 0.01, 7.0, 0.95, 0.5


def judge(r: dict, killed_at: float | None = None) -> dict:
    if r.get("error"):
        return {"passed": False, "error": r["error"]}
    live = r["mode"] == "live"
    rows = r["frames"]
    drawn = [x for x in rows if x.get("screen")]
    plain = [x for x in rows if x.get("screen") == "plain"]
    pts = sorted(x["pts"] for x in drawn)
    step = float(np.median(np.diff(pts))) if len(pts) > 1 else 1.0
    missing = round((pts[-1] - pts[0]) / step) + 1 - len(set(pts)) if pts else 0
    lost = "driver stopped" in (r.get("no_filter") or "")
    fps = 90000 / step
    errors = [x["picture_error"] for x in plain if x.get("picture_error")]
    if live:
        c = (r.get("sound") or {}).get("counts") or {}
        off = np.array([x["after_sound_ms"] for x in drawn if x.get("after_sound_ms") is not None])
        near = float((np.abs(off) <= NEAR_MS).mean()) if len(off) else 0.0
        together = near >= NEAR_SHARE and c.get("late") == 0 and c.get("missing") == 0 and c.get("played", 0) > 0
        worst = float(np.abs(off).max()) if len(off) else None
    else:
        d = r["draw_minus_audio_ms"]
        near, worst = None, max(abs(d["min"]), abs(d["max"]))
        together = d["p95_abs"] <= NEAR_MS and r["audio"]["late"] == 0 and r["audio"]["scheduled"] > 0
    # with a lost device the first frames came from the GPU; otherwise all are plain
    killed_at = killed_at or r.get("test_lost_at")
    behind = sum(x["drawn"] - x["due"] > LATE_MS for x in drawn)
    undrawn = missing + len(rows) - len(drawn)
    back = None
    if lost:
        to_dead = sum(x["screen"] == "gpu" and x["drawn"] > (killed_at or 0) for x in drawn)
        back = plain[0]["drawn"] - killed_at if plain and killed_at else None
        all_drawn = bool(killed_at and plain) and (undrawn + behind + to_dead) / fps <= LOST_S and 0 <= back <= 1000 * LOST_S
    else:
        to_dead = 0
        all_drawn = undrawn == 0 and len(plain) == len(drawn) > 0 and behind < LATE_SHARE * len(rows)
    checks = {"says_why": bool(r.get("no_filter")),
              "all_drawn": bool(all_drawn and r["counts"]["late"] < LATE_SHARE * len(rows)),
              "right_picture": bool(errors and max(e["bt709"] for e in errors) <= COLOUR_BAR
                                    and np.mean([e["bt601"] for e in errors]) > COLOUR_BAR),
              "sound_together": bool(together)}
    return {"passed": all(checks.values()), "checks": checks, "why": r.get("no_filter"), "frames": len(rows),
            "drawn_plain": len(plain), "drawn_by_gpu": len(drawn) - len(plain), "missing": missing,
            "late": r["counts"]["late"], "drawn_late": behind, "given_to_dead_device": to_dead,
            "plain_after_loss_ms": back,
            "late_after_loss": sum(x["drawn"] - x["due"] > LATE_MS and x["due"] > killed_at for x in drawn) if lost and killed_at else None,
            "pictures_compared": len(errors),
            "colours_by": r.get("plain_colours"), "colour_error_max": max((e["bt709"] for e in errors), default=None),
            "colour_error_bt601_mean": float(np.mean([e["bt601"] for e in errors])) if errors else None,
            "frames_near_their_sound": near, "furthest_from_sound_ms": worst}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--killed", nargs="*", default=[], help="NAME=MS: when the graphics process was ended (ms since the epoch)")
    ap.add_argument("reports", type=Path, nargs="+")
    args = ap.parse_args()
    killed = {k: float(v) for k, v in (x.split("=") for x in args.killed)}
    out = {}
    for p in args.reports:
        name = p.stem.removeprefix("web_")
        out[name] = judge(json.loads(p.read_text(encoding="utf-8")), killed.get(name))
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, v in out.items():
        print(f"{'PASSED' if v['passed'] else 'FAILED'} {name}: " + json.dumps({k: x for k, x in v.items() if k != "passed"}))
    return 0 if all(v["passed"] for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
