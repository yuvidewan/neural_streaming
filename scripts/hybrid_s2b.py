"""Step 2b of docs/PLAN_more_savings.md: corrections of the filter in the player and the live sender.

    python scripts/hybrid_s2b.py streams                 # the test streams in C:/hybrid_scratch/web (s2b_*)
    python scripts/hybrid_s2b.py exact rtx|intel         # pass mark 1: every frame in Chrome on that chip against the
        64-bit reference: camera (starts in the middle), screen (B-frames), light, and the two older check streams
    python scripts/hybrid_s2b.py speed rtx|intel         # pass mark 2: 60 s, 1080p60 on the RTX, 720p30 on Intel
    python scripts/hybrid_s2b.py savings                 # pass mark 5: the live sender's own streams against the scorer
    python scripts/hybrid_s2b.py verdict                 # everything, with pass mark 3 (hybrid_live.py) and 4
        (hybrid_broken.py messages, broken_node.mjs, broken.html), into s2b_verdict.json / .txt

Results in outputs/p21_more_savings/step2b (`--out DIR` for trials).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_broken as hb  # noqa: E402
import hybrid_h3 as h3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "p21_more_savings" / "step2b"
WEB = Path("C:/hybrid_scratch/web")
PY = sys.executable
FILE = "decoder=software&stream=/scratch/"
# name -> (stream, width, height); the last two are the older check streams (21-byte messages)
EXACT = {"camera": ("s2b_camera.ts", 1920, 1080), "screen": ("s2b_screen.mp4", 1920, 1080), "light": ("s2b_light.ts", 1280, 720),
         "old_light": ("player_light_720p.ts", 1280, 720), "old_camera": ("player_pilot_1080p_tampered.ts", 1920, 1080)}
SPEED = {"rtx": ("s2b_speed_1080p60.ts", 1920, 1080, 60), "intel": ("s2b_speed_720p30.ts", 1280, 720, 30)}


def run(*args) -> None:
    subprocess.run([PY, "-W", "ignore", *map(str, args)], check=True, cwd=ROOT)


def cmd_streams(_args) -> int:
    import hybrid_plain_runs as runs
    from nvc.hybrid import sei  # noqa: F401
    small = ["--width", 1280, "--height", 720, "--sources", *runs.CAMERA]
    live = ["scripts/hybrid_live.py", "run", "--name", "s2b_stream", "--unpaced", "--report", WEB / "s2b_stream.json"]
    run("scripts/hybrid_savings.py", "stream", "--set", "screen", "--base", "x264_default", "--video", "slides", "--value", 38, "--out", WEB / "s2b_screen.264")
    run(*live, "--seconds", 6, "--value", 3000, "--stream", WEB / "s2b_camera.264")
    run(*live, "--seconds", 4, "--value", 1500, "--stream", WEB / "s2b_light.264", *small)
    run(*live, "--seconds", 62, "--value", 1500, "--stream", WEB / "s2b_speed_720p30.264", *small)
    run(*live, "--seconds", 62, "--fps", 60, "--value", 6000, "--stream", WEB / "s2b_speed_1080p60.264")
    for name, fps in (("s2b_screen.mp4", 30), ("s2b_camera.ts", 30), ("s2b_light.ts", 30), ("s2b_speed_720p30.ts", 30), ("s2b_speed_1080p60.ts", 60)):
        run("scripts/hybrid_live.py", "mux", "--video", (WEB / name).with_suffix(".264"), "--out", WEB / name, "--fps", fps)
    whole = (WEB / "s2b_camera.ts").read_bytes()                # a viewer who comes in in the middle of a picture
    (WEB / "s2b_camera.ts").write_bytes(whole[188 * (len(whole) // 188 * 27 // 100):])
    return 0


def cmd_exact(args) -> int:
    names = args.only or list(EXACT)
    ok = hb.chrome({f"exact_{n}_{args.chip}": f"{FILE}{EXACT[n][0]}&mode=verify" for n in names}, args.chip)
    for n in names if ok else []:
        stream, w, h = EXACT[n]
        r = subprocess.run([PY, "-W", "ignore", "scripts/hybrid_player_check.py", "--results", str(args.out / f"web_exact_{n}_{args.chip}.json"),
                            "--stream", str(WEB / stream), "--width", str(w), "--height", str(h),
                            "--out", str(args.out / f"exact_{n}_{args.chip}.json")], cwd=ROOT)
        ok &= r.returncode == 0
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("streams")
    s = sub.add_parser("exact")
    s.add_argument("chip", choices=["rtx", "intel"])
    s.add_argument("--only", nargs="*", choices=list(EXACT))
    for s in sub.choices.values():
        s.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h3.RESULTS = args.out
    return {"streams": cmd_streams, "exact": cmd_exact}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
