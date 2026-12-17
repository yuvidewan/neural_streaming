"""End-to-end delay of a live run (docs/PLAN_hybrid.md, phase 3, live input; R8): join the sender's
report (scripts/hybrid_live.py run --live ...) with the live player's (player.html?live=...).

    python scripts/hybrid_live_check.py --sender outputs/p20_hybrid_phase3/<run>.json \
        --player outputs/p20_hybrid_phase3/web_<name>.json --out <report.json>

Sender and player run on the same machine, so both clocks are its wall clock. A frame's index is
its PTS x fps / 90000 (the live muxer starts at PTS 0 with no mux delay). Per frame:
capture (the sender's capture slot) -> sent (its access unit written, side message included) ->
arrival at the player -> drawn. Reported: the end-to-end delay (capture -> drawn) and its parts,
late and missing frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    if not len(x):
        return {}
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()),
            "min": float(x.min())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sender", type=Path, required=True)
    ap.add_argument("--player", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    s = json.loads(args.sender.read_text(encoding="utf-8"))
    p = json.loads(args.player.read_text(encoding="utf-8"))
    fps = s["summary"]["fps_target"]
    base = s["clock"]["t0_perf"] + s["clock"]["wall_minus_perf"]          # wall time of t0 (s)
    capture = {r["i"]: base + r["in"] for r in s["records"]}
    sent = {r["i"]: base + r["out"] for r in s["records"]}
    rows = [r for r in p["frames"] if r.get("drawn")]
    idx = [round(r["pts"] * fps / 90000) for r in rows]
    e2e = [r["drawn"] / 1000 - capture[i] for r, i in zip(rows, idx) if i in capture]
    sender_part = [sent[i] - capture[i] for i in idx if i in capture]
    network = [r["arrival"] / 1000 - sent[i] for r, i in zip(rows, idx) if i in sent]
    player = [(r["drawn"] - r["arrival"]) / 1000 for r in rows]
    first, last = (min(idx), max(idx)) if idx else (None, None)
    missing = sorted(set(range(first, last + 1)) - set(idx)) if idx else []
    report = {"frames_sent": len(s["records"]), "frames_drawn": len(rows), "first_index": first,
              "last_index": last, "missing_between": len(missing),
              "late": p.get("counts", {}).get("late"), "counts": p.get("counts"),
              "buffer_ms": p.get("buffer_ms"),
              "end_to_end_s": stats(e2e), "sender_s": stats(sender_part),
              "sent_to_arrival_s": stats(network), "arrival_to_drawn_s": stats(player),
              "under_2s": int(sum(1 for x in e2e if x < 2.0)), "frames_joined": len(e2e)}
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
