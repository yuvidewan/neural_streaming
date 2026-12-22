"""full_fix (spatial v2 trained again with the calibration fix) next to the filters shipped today
(docs/PLAN_hybrid.md, "The pilot has the same calibration flaw; the new order").

    python scripts/hybrid_full_fix.py    # full_fix_scores.json / .txt

BD-rate against each trained base, in the same scorer as gate H4 and the pilot check
(hybrid_v2_eval.py: own fitted map per base, sender rule, real SEI bytes). Camera next to shipped
full v2 and the shipped pilot, screen and animation next to shipped full v2. Reported for gate
H5's baseline and for the user's later decision, with gate H4's bars for reference; no new bar.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_v2_eval as E  # noqa: E402

BASES = list(E.TRAINED)
SETS = ["camera1080", "screen", "anim"]


def h4_ok(set_name: str, base: str, per: dict[str, float]) -> bool:
    """Gate H4's bar for this setting (reference only: H4's verdict does not change)."""
    if set_name == "camera1080":
        return E.mean(per.values()) <= E.H4_CAMERA[base]
    return E.mean(per.values()) <= -3.0 and max(per.values()) <= 0.0


def compare(rates: dict) -> dict:
    """rates: (model, base, set) -> video -> BD-rate (%), for full, full_fix and, on camera, pilot."""
    rows = {}
    for s in SETS:
        for b in BASES:
            old, new, pilot = (rates.get((m, b, s)) for m in ("full", "full_fix", "pilot"))
            r = {"full": old, "full_fix": new, "mean_full": E.mean(old.values()),
                 "mean_full_fix": E.mean(new.values()), "worst_full_fix": max(new.values()),
                 "videos_worse": sorted(v for v in new if new[v] > old[v]),
                 "h4_bar_met": h4_ok(s, b, new)}
            r["points_ahead"] = r["mean_full"] - r["mean_full_fix"]
            if pilot is not None:
                r["pilot"], r["mean_pilot"] = pilot, E.mean(pilot.values())
                r["points_ahead_of_pilot"] = r["mean_pilot"] - r["mean_full_fix"]
            rows[f"{s}/{b}"] = r
    return {"settings": rows, "settings_better": sum(r["points_ahead"] > 0 for r in rows.values()),
            "pairs": sum(len(r["full_fix"]) for r in rows.values()),
            "pairs_worse": sum(len(r["videos_worse"]) for r in rows.values()),
            "h4_bars_met": sum(r["h4_bar_met"] for r in rows.values())}


def text(c: dict) -> str:
    lines = ["SPATIAL V2 WITH THE CALIBRATION FIX (full_fix) NEXT TO THE SHIPPED FILTERS (BD-rate vs "
             "each base, sender rule, real SEI bytes; reported, no new bar)"]
    for key, r in c["settings"].items():
        s, b = key.split("/")
        pilot = (f"  shipped pilot {r['mean_pilot']:+6.2f}% ({r['points_ahead_of_pilot']:+.2f})"
                 if "pilot" in r else "")
        lines.append(f"  {s:10s} {b:24s} shipped v2 {r['mean_full']:+6.2f}%  full_fix "
                     f"{r['mean_full_fix']:+6.2f}% ({r['points_ahead']:+.2f}){pilot}  worst clip "
                     f"{r['worst_full_fix']:+6.2f}%  [gate H4 bar {'met' if r['h4_bar_met'] else 'missed'}]")
        for v in sorted(r["full_fix"]):
            p = f"  pilot {r['pilot'][v]:+6.2f}%" if "pilot" in r else ""
            lines.append(f"    {v:32s} shipped v2 {r['full'][v]:+6.2f}%  full_fix {r['full_fix'][v]:+6.2f}%{p}")
    lines.append(f"  better than shipped v2 on {c['settings_better']} of {len(c['settings'])} settings; "
                 f"{c['pairs_worse']} of {c['pairs']} base-video pairs worse; gate H4's bar met on "
                 f"{c['h4_bars_met']} of {len(c['settings'])} (reference only, H4's verdict stands)")
    return "\n".join(lines) + "\n"


def main() -> int:
    E.below_normal_priority()
    rates = {(m, b, s): E.bd_rates(m, b, s) for s in SETS for b in BASES
             for m in (("full", "full_fix", "pilot") if s == "camera1080" else ("full", "full_fix"))}
    c = compare(rates)
    every = E.bd_rates("full_fix", "x264_lowdelay", "camera1080", key="full")
    c["camera_x264_lowdelay_15_level_search"] = {"per_video": every, "mean": E.mean(every.values())}
    E.write_json(E.OUT / "full_fix_scores.json", c)
    t = text(c) + (f"  camera x264 low-delay with the 15-level search instead of the sender rule: "
                   f"{E.mean(every.values()):+.2f}%\n")
    (E.OUT / "full_fix_scores.txt").write_text(t, encoding="utf-8")
    print(t, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
