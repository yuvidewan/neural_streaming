"""End-to-end delay of a live run (docs/PLAN_hybrid.md, phase 3, live input; R8): join the sender's
report (scripts/hybrid_live.py run --live ...) with the live player's (player.html?live=...).

    python scripts/hybrid_live_check.py --sender outputs/p20_hybrid_phase3/<run>.json \
        --player outputs/p20_hybrid_phase3/web_<name>.json --out <report.json>

Sender and player run on the same machine, so both clocks are its wall clock. A frame's index is
its PTS x fps / 90000 (the live muxer starts at PTS 0 with no mux delay). Per frame:
capture (the sender's capture slot) -> sent (its access unit written, side message included) ->
arrival at the player -> drawn. Reported: the end-to-end delay (capture -> drawn) and its parts,
late and missing frames.

With sound in the stream, also the bars of phase 3's live sound test (fixed in the plan before
any run, 2026-12-23): sound and picture together, no breaks, every test beep in its place
(--audio beeps, player &beeps=1), and the picture no worse.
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


# live sound's bars (docs/PLAN_hybrid.md, 2026-12-23)
NEAR_MS, NEAR_SHARE = 7.0, 0.95                  # 95% of frames this close to their sound
SOUND_EARLY_MS, SOUND_LATE_MS = 40.0, 60.0       # EBU R37: none outside
BEEP_MS = 5.0
DELAY_MEDIAN_S, LATE_SHARE = 0.60, 0.01
MIN_SOUND_S = 55.0                               # a run "of 60 s"


def judge_sound(player: dict, report: dict) -> dict:
    snd = player["sound"]
    first, last = snd["first_pts"], snd["last_pts"]
    if first is None:
        return {"passed": False, "why": "no sound was played"}
    drawn = [r for r in player["frames"] if r.get("drawn")]
    heard = [r for r in drawn if first <= r["pts"] < last]
    off = np.array([r["after_sound_ms"] for r in heard if r.get("after_sound_ms") is not None])
    near = float((np.abs(off) <= NEAR_MS).mean()) if len(off) else 0.0
    # positive: the frame was drawn after its sound was heard (the sound came early)
    in_time = bool(len(off) and len(off) == len(heard) and near >= NEAR_SHARE
                   and off.max() <= SOUND_EARLY_MS and off.min() >= -SOUND_LATE_MS)
    ten_s = 90000 * 10
    c = snd["counts"]
    # the beeps are at whole seconds; the first and last sounds may cut one
    want = [k for k in range(1, int(last // 90000) + 1) if first < k * 90000 and k * 90000 + 4500 < last]
    starts = [b for b in snd["beeps"] or [] if want and -45000 <= b - want[0] * 90000
              and b - want[-1] * 90000 < 45000]
    beep_off = [min(((b - k * 90000) / 90 for b in starts), key=abs, default=float("inf")) for k in want]
    beeps_ok = bool(want and len(starts) == len(want) and max(map(abs, beep_off)) <= BEEP_MS)
    counts = report["counts"]
    late = counts["late"] / max(1, report["frames_drawn"])
    picture_ok = bool(report["end_to_end_s"].get("median", 9) <= DELAY_MEDIAN_S and late < LATE_SHARE
                      and report["missing_between"] == 0 and counts["crc_mismatch"] == 0)
    bars = {"in_time": in_time, "no_breaks": c["late"] == 0 and c["missing"] == 0,
            "right_sound": beeps_ok, "picture_no_worse": picture_ok}
    seconds = (last - first) / 90000
    begin = off[[r["pts"] < first + ten_s for r in heard]] if len(off) == len(heard) else off[:0]
    end = off[[r["pts"] >= last - ten_s for r in heard]] if len(off) == len(heard) else off[:0]
    return {"passed": all(bars.values()) and seconds >= MIN_SOUND_S, "bars": bars, "sound_s": seconds,
            "long_enough": seconds >= MIN_SOUND_S, "frames_heard": len(heard), "frames_measured": len(off),
            "drawn_after_sound_ms": {**stats(off), "p95_abs": float(np.percentile(np.abs(off), 95)) if len(off) else None,
                                     "share_within_7ms": near},
            "median_first_10s_ms": float(np.median(begin)) if len(begin) else None,
            "median_last_10s_ms": float(np.median(end)) if len(end) else None,
            "counts": c, "beeps_expected": len(want), "beeps_found": len(starts),
            "beep_offset_max_ms": max(map(abs, beep_off), default=None),
            "output_latency_s": snd["output_latency_s"]}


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
    if p.get("sound"):
        report["sound"] = judge_sound(p, report)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
