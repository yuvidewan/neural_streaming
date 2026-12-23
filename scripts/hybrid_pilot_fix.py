"""The fixed pilot's follow-up (docs/PLAN_hybrid.md, "The pilot has the same calibration flaw";
queued by the user on 2026-12-21 after pilot_fix met its rule, +0.70 points on x264 low-delay).

    python scripts/hybrid_pilot_fix.py camera    # pilot_fix_bases.json / .txt
    python scripts/hybrid_pilot_fix.py qsv       # pilot_fix_qsv.json / .txt

Its camera BD-rate next to the shipped pilot's, in the same scorer as gate H4 and the pilot check
(hybrid_v2_eval.py: own fitted map per base, sender rule, real SEI bytes): `camera` on the four
trained bases, `qsv` on QSV low-delay, a base no filter trained on (queued by the user on
2026-12-23, run_pilotfix_qsv.sh). Reported for the user's decision, with gate H4's camera bars for
reference; no new bar.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_v2_eval as E  # noqa: E402

BASES = ["x264_lowdelay", "x264_default", "x264_veryfast_lowdelay", "nvenc_lowlatency"]
QSV = ["qsv_lowdelay"]


def compare(old: dict[str, dict[str, float]], new: dict[str, dict[str, float]], bases=BASES) -> dict:
    """old / new: base -> video -> BD-rate (%) for the shipped pilot and pilot_fix."""
    rows = {}
    for b in bases:
        o, n = old[b], new[b]
        mo, mn = E.mean(o.values()), E.mean(n.values())
        rows[b] = {"shipped": o, "fix": n, "mean_shipped": mo, "mean_fix": mn,
                   "points_ahead": mo - mn, "h4_bar": E.H4_CAMERA[b],
                   "videos_worse": sorted(v for v in n if n[v] > o[v])}
    return {"bases": rows,
            "bases_better": sum(r["points_ahead"] > 0 for r in rows.values()),
            "videos_worse": sum(len(r["videos_worse"]) for r in rows.values())}


def text(c: dict, where: str = "ON THE FOUR TRAINED BASES") -> str:
    lines = [f"PILOT WITH THE CALIBRATION FIX {where} (camera, BD-rate vs each base, "
             "sender rule, real SEI bytes; reported, no new bar)"]
    for b, r in c["bases"].items():
        lines.append(f"  {b:24s} shipped pilot {r['mean_shipped']:+6.2f}%  with the fix {r['mean_fix']:+6.2f}%  "
                     f"({r['points_ahead']:+.2f} points)  [gate H4 camera bar {r['h4_bar']:+.1f}%]")
        for v in sorted(r["fix"]):
            lines.append(f"    {v:24s} shipped {r['shipped'][v]:+6.2f}%  with the fix {r['fix'][v]:+6.2f}%  "
                         f"({r['shipped'][v] - r['fix'][v]:+.2f})")
    lines.append(f"  better on {c['bases_better']} of {len(c['bases'])} bases; "
                 f"{c['videos_worse']} base-video pairs worse with the fix")
    return "\n".join(lines) + "\n"


def report(stem: str, bases: list[str], **where) -> int:
    old = {b: E.bd_rates("pilot", b, "camera1080") for b in bases}
    new = {b: E.bd_rates("pilot_fix", b, "camera1080") for b in bases}
    c = compare(old, new, bases)
    E.write_json(E.OUT / f"{stem}.json", c)
    t = text(c, **where)
    (E.OUT / f"{stem}.txt").write_text(t, encoding="utf-8")
    print(t, end="")
    return 0


def cmd_camera(_args) -> int:
    return report("pilot_fix_bases", BASES)


def cmd_qsv(_args) -> int:
    return report("pilot_fix_qsv", QSV, where="ON QSV LOW-DELAY, A BASE NO FILTER TRAINED ON")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("camera").set_defaults(func=cmd_camera)
    sub.add_parser("qsv").set_defaults(func=cmd_qsv)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
