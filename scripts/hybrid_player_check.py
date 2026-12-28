"""Check what the web player showed (web/hybrid/player.html?mode=verify) against an independent
reference (docs/PLAN_hybrid.md, the player; R12, R18, R22).

    python scripts/hybrid_player_check.py --results outputs/p20_hybrid_phase3/web_<name>.json \
        --stream C:/hybrid_scratch/web/<stream>.264 --width 1920 --height 1080 --out <report.json>

The reference: ffmpeg decodes the stream frame by frame; the side messages are read by the
sender's code (src/nvc/hybrid/sei.py); the player's rule is applied (a message sets "trusted"
when its frame's CRC-32 matches and the version is known, until the next message; trusted and a
level 0..14 means the filter, with its last layer corrected where the message says so
(docs/PLAN_more_savings.md, step 2b), anything else the decoded frame); the filter is the 64-bit
integer reference (src/nvc/hybrid/intfilter.py, `int_forward_torch`), not the player's WebGPU code.
Every frame's decoded hash, what was shown and the shown frame's hash must match. A stream that starts
in the middle is played from its first keyframe on. With B-frames: messages in decode order, pictures
and trust in display order.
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
from nvc.hybrid import correction, h264, intfilter, sei  # noqa: E402
from nvc.hybrid.live import _read_exact, split_planes  # noqa: E402

# every version in web/hybrid/models.json (R22: released models stay)
VERSIONS = {11: "C:/hybrid_scratch/v2_light_fix/int_tables.npz", 10: "C:/hybrid_scratch/s3_c/int_tables.npz",
            9: "C:/hybrid_scratch/h2_fix/int_tables.npz", 8: "C:/hybrid_scratch/v2_full_fix/int_tables.npz",
            2: "C:/hybrid_scratch/v2_light/int_tables.npz", 6: "C:/hybrid_scratch/h2_int/int_tables.npz",
            1: "C:/hybrid_scratch/v2_full/int_tables.npz"}


UNITS = {11: "light_fix", 10: "s3_c", 9: "pilot_fix", 8: "full_fix", 2: "light"}      # versions that take corrections -> their configuration


class Reference:
    """The filters of the released versions, corrected or not, in 64-bit integers."""

    def __init__(self, known: dict[int, Path], device: str) -> None:
        self.known, self.device = known, torch.device(device)
        self.tables: dict[int, dict] = {}
        self.ready: tuple = (None, None)                   # (version, correction) and its tables, the last one used

    def load(self, version: int, data: bytes):
        if self.ready[0] != (version, data):
            if version not in self.tables:
                self.tables[version] = load_tables(self.known[version])
            tables = self.tables[version]
            if data:
                config = Path(__file__).resolve().parents[1] / "configs" / f"hybrid_correction_{UNITS[version]}.json"
                units = np.array(json.loads(config.read_text(encoding="utf-8"))["units"])
                q, step = correction.decode(data, len(units) - 1)
                tail = correction.fold(tables["layers"]["tail"], q, step, units)
                tables = {**tables, "layers": {**tables["layers"], "tail": tail}}
            self.ready = ((version, data), intfilter.tables_to_torch(tables, self.device))
        return self.ready[1]

    def __call__(self, flat: np.ndarray, w: int, h: int, now: sei.Tracked) -> np.ndarray:
        planes = [torch.from_numpy(np.array(p))[None, None].to(self.device) for p in split_planes(flat, w, h)]
        res = intfilter.int_forward_torch(self.load(now.version, now.data), *planes, torch.tensor([now.level], device=self.device))
        return np.concatenate([p[0, 0].cpu().numpy().ravel() for p in res])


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


def expected(stream: bytes, w: int, h: int, known: dict[int, Path], device: str = "cuda"):
    """Per frame, in display order: what the player must have done (the keys of `compare`)."""
    sp = sei.AccessUnitSplitter()
    units = sp.feed(stream) + sp.flush()
    first = next(i for i, au in enumerate(units) if sei.is_idr(au))
    units = units[first:]
    pictures = h264.parse_stream(b"".join(units))              # in display order
    if len(pictures) != len(units):
        raise SystemExit(f"{len(units)} access units, {len(pictures)} pictures")
    tracker = sei.Tracker()
    sides = [sei.read_side(au) for au in units]
    in_force = [tracker.next(s, sei.is_idr(au)) for s, au in zip(sides, units)]
    reference = Reference(known, device)
    trusted, out = False, []
    for pic, flat in zip(pictures, decoded_frames(b"".join(units), w, h)):
        own, now = sides[pic.decode_index], in_force[pic.decode_index]
        own = None if own is sei.DAMAGED else own
        crc_ok = None
        if own is not None:
            crc_ok = own.crc == sei.frame_crc(*split_planes(flat, w, h))
            trusted = crc_ok and own.version in known
        on = trusted and now is not None and now.level != sei.OFF
        shown = reference(flat, w, h, now) if on else flat
        out.append({"in": hashlib.sha256(flat).hexdigest(), "shown": "filter" if on else "plain",
                    "out": hashlib.sha256(shown).hexdigest(),
                    "version": None if now is None else now.version,
                    "level": None if now is None else now.level,
                    "correction": now.ident or None if now is not None else None,
                    "message": own is not None, "crc_ok": crc_ok})
    return out


def compare(web_rows: list[dict], ref: list[dict]) -> dict:
    keys = ("in", "shown", "out", "version", "level", "correction", "message", "crc_ok")
    bad = {k: 0 for k in keys}
    for w, r in zip(web_rows, ref):
        for k in keys:
            if w.get(k) != r[k]:
                bad[k] += 1
    return {"frames_browser": len(web_rows), "frames_reference": len(ref), "mismatches": bad,
            "filtered": sum(r["shown"] == "filter" for r in ref),
            "corrected": sum(r["shown"] == "filter" and r["correction"] is not None for r in ref), "plain": sum(r["shown"] == "plain" for r in ref),
            "crc_mismatch_frames": sum(r["crc_ok"] is False for r in ref),
            "exact": len(web_rows) == len(ref) and not any(bad.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    web = json.loads(args.results.read_text(encoding="utf-8"))
    known = {v: Path(p) for v, p in VERSIONS.items() if Path(p).is_file()}
    data = args.stream.read_bytes()
    if data[:1] == b"\x47" or data[4:8] == b"ftyp":                     # MPEG-TS, MP4: the video, as muxed
        data = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(args.stream),
                               "-map", "0:v", "-c", "copy", "-f", "h264", "-"],
                              capture_output=True, check=True).stdout
    ref = expected(data, args.width, args.height, known, args.device)
    report = {"stream": str(args.stream), "gpu": web.get("gpu"), "decoder": web.get("decoder"),
              "user_agent": web.get("user_agent"), **compare(web["frames"], ref)}
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("decoder", "user_agent")}), flush=True)
    return 0 if report["exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
