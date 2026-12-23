"""Check what the web player showed (web/hybrid/player.html?mode=verify) against an independent
reference (docs/PLAN_hybrid.md, the player; R12, R18, R22).

    python scripts/hybrid_player_check.py --results outputs/p20_hybrid_phase3/web_<name>.json \
        --stream C:/hybrid_scratch/web/<stream>.264 --width 1920 --height 1080 --out <report.json>

The reference: ffmpeg decodes the stream frame by frame; the side messages are read by the
sender's code (src/nvc/hybrid/sei.py); the player's rule is applied (a message sets "trusted"
when its frame's CRC-32 matches and the version is known, until the next message; trusted and a
level 0..14 means the filter, anything else the decoded frame); the filter is the exact integer
filter on the CPU (src/nvc/hybrid/fastint.py, checked against the NumPy reference), not the
player's WebGPU code. Every frame's decoded hash, what was shown and the shown frame's hash must
match. Streams must have no B-frames (decode order = display order).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hybrid import load_tables  # noqa: E402
from nvc.hybrid import fastint, sei  # noqa: E402
from nvc.hybrid.live import SliceInfo, _read_exact, split_planes  # noqa: E402

# every version in web/hybrid/models.json (R22: released models stay)
VERSIONS = {9: "C:/hybrid_scratch/h2_fix/int_tables.npz", 8: "C:/hybrid_scratch/v2_full_fix/int_tables.npz",
            2: "C:/hybrid_scratch/v2_light/int_tables.npz", 6: "C:/hybrid_scratch/h2_int/int_tables.npz",
            1: "C:/hybrid_scratch/v2_full/int_tables.npz"}


def decoded_frames(stream: bytes, w: int, h: int, ffmpeg: str = "ffmpeg"):
    proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-",
                             "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)

    def feed() -> None:
        try:
            proc.stdin.write(stream)
        except OSError:
            pass
        finally:
            proc.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    size = w * h * 3 // 2
    while True:
        data = _read_exact(proc.stdout, size)
        if data is None:
            break
        yield np.frombuffer(data, np.uint8)
    proc.wait()


def expected(stream: bytes, w: int, h: int, known: dict[int, Path]):
    """Per frame: (decoded sha, shown, shown sha, version, level, message, crc_ok)."""
    sp = sei.AccessUnitSplitter()
    units = sp.feed(stream) + sp.flush()
    info = SliceInfo()
    if any(info(au).slice_type == "B" for au in units):
        raise SystemExit("the check needs a stream without B-frames")
    filters: dict[int, fastint.FastInt] = {}
    trusted, tracked = False, None
    out = []
    for i, flat in enumerate(decoded_frames(stream, w, h)):
        own = sei.read_side(units[i])
        crc_ok = None
        if own is not None:
            tracked = own
            crc_ok = own.crc == sei.frame_crc(*split_planes(flat, w, h))
            trusted = crc_ok and own.version in known
        on = trusted and tracked is not None and tracked.level != sei.OFF
        if on:
            if tracked.version not in filters:
                filters[tracked.version] = fastint.FastInt(load_tables(known[tracked.version]), "cpu")
            y, u, v = (torch.from_numpy(np.array(p))[None, None] for p in split_planes(flat, w, h))
            res = filters[tracked.version].forward(y, u, v, torch.tensor([tracked.level]))
            shown = np.concatenate([p[0, 0].numpy().ravel() for p in res])
        else:
            shown = flat
        out.append({"in": hashlib.sha256(flat).hexdigest(), "shown": "filter" if on else "plain",
                    "out": hashlib.sha256(shown).hexdigest(),
                    "version": None if tracked is None else tracked.version,
                    "level": None if tracked is None else tracked.level,
                    "message": own is not None, "crc_ok": crc_ok})
    return out


def compare(web_rows: list[dict], ref: list[dict]) -> dict:
    keys = ("in", "shown", "out", "version", "level", "message", "crc_ok")
    bad = {k: 0 for k in keys}
    for w, r in zip(web_rows, ref):
        for k in keys:
            if w.get(k) != r[k]:
                bad[k] += 1
    return {"frames_browser": len(web_rows), "frames_reference": len(ref), "mismatches": bad,
            "filtered": sum(r["shown"] == "filter" for r in ref), "plain": sum(r["shown"] == "plain" for r in ref),
            "crc_mismatch_frames": sum(r["crc_ok"] is False for r in ref),
            "exact": len(web_rows) == len(ref) and not any(bad.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    web = json.loads(args.results.read_text(encoding="utf-8"))
    known = {v: Path(p) for v, p in VERSIONS.items() if Path(p).is_file()}
    data = args.stream.read_bytes()
    if len(data) >= 376 and data[0] == 0x47 and data[188] == 0x47:      # MPEG-TS: its video, as muxed
        data = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(args.stream),
                               "-map", "0:v", "-c", "copy", "-f", "h264", "-"],
                              capture_output=True, check=True).stdout
    ref = expected(data, args.width, args.height, known)
    report = {"stream": str(args.stream), "gpu": web.get("gpu"), "decoder": web.get("decoder"),
              "user_agent": web.get("user_agent"), **compare(web["frames"], ref)}
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("decoder", "user_agent")}), flush=True)
    return 0 if report["exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
