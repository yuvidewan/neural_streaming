"""Phase-2 training pairs (docs/PLAN_hybrid.md, amendments 1b and 1b-2).

Every decoded version carries its setting, its rate value and, per frame, the mean slice QP and
the IDR flag read from the stream by our own parser (the label is `pairs.qp_level`). Random draws
come from a generator seeded by the set and clip name, so a rebuild gives the same pairs.

Sets written to --out (default D:/hybrid_pairs):
  davis_v2, vimeo4_v2, vimeo5_v2   the pilot's sources (read from its pair files): the pilot's
                                   x264 low-delay versions again (same CRF, same output), plus
                                   2 rate points of each new setting (DAVIS) or 2 copies with
                                   settings drawn from the five (Vimeo)
  davis360_v2                      DAVIS at 640x360 (ladder downscale), 3 copies from six settings
  screen_v2                        the generated screen clips, 3 copies from six settings
  anim_v2, anim_half_v2            the Cosmos Laundromat segments at 2048x858 and 1024x428
  up_davis, up_vimeo4, up_vimeo5,
  up_screen, up_anim               the upscaler's pairs: the source downscaled by 2, coded and
                                   decoded at half size, against the full-size source

    python scripts/hybrid_v2_pairs.py --sets davis_v2,vimeo4_v2 --workers 8
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from nvc.hybrid import pairs as hp  # noqa: E402

PILOT = Path("C:/hybrid_scratch/pairs")
SCREEN = Path("C:/hybrid_scratch/screen/train")
COSMOS = Path("C:/hybrid_scratch/cosmos_png")
COSMOS_LIST = Path(__file__).resolve().parents[1] / "outputs/p19_hybrid_phase2/cosmos_frames.json"
BASE = "x264_lowdelay"
NEW = ["x264_default", "x264_veryfast_lowdelay", "x264_default_visual", "nvenc_lowlatency",
       "nvenc_cbr"]
SIX = [BASE] + NEW
RATE = (18, 46)
SCALE = "lanczos+accurate_rnd+full_chroma_int"
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv:flags=" + SCALE


def frame_bytes(w: int, h: int) -> int:
    return w * h * 3 // 2


def resize(raw: np.ndarray, w: int, h: int, nw: int, nh: int, cw: int | None = None,
           ch: int | None = None) -> np.ndarray:
    """Optional top-left crop to cw x ch, then the ladder's lanczos scale, 4:2:0 to 4:2:0."""
    vf = []
    if cw is not None:
        vf.append(f"crop={cw}:{ch}:0:0")
    if (nw, nh) != (cw or w, ch or h):
        vf.append(f"scale={nw}:{nh}:flags={SCALE}")
    if not vf:
        return raw
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-i", "-", "-vf", ",".join(vf),
                          "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
                         input=raw.tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8)


def draw_value(rng: random.Random, arm: str, raw: np.ndarray, w: int, h: int, fps: float) -> int:
    """CRF or QP uniform in 18..46; a CBR bitrate is what x264 low-delay reaches on this clip
    at a CRF drawn the same way (kbit/s)."""
    value = rng.randint(*RATE)
    if arm != "nvenc_cbr":
        return value
    _, size, _, _ = hp.encode_any(raw, w, h, BASE, value, fps)
    frames = raw.size // frame_bytes(w, h)
    return max(50, round(size * 8 / (frames / fps) / 1000))


def code(job):
    """One decoded version: (key, decoded, version record). A missing rate value is drawn here,
    from a generator seeded by the set, the clip and the version's index."""
    key, raw, w, h, arm, value, fps, low, seed = job
    if low is not None:
        raw = resize(raw, w, h, low[0], low[1])
        w, h = low
    for attempt in range(6):
        try:
            v = value if value is not None else draw_value(random.Random(seed), arm, raw, w, h, fps)
            decoded, size, qps, idr = hp.encode_any(raw, w, h, arm, v, fps)
            break
        except RuntimeError:
            # NVENC can refuse a session when the GPU is busy; the same job is simply retried
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))
    value = v
    return key, decoded, {"arm": arm, "value": value, "bytes": size, "qps": qps, "idr": idr}


# --------------------------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------------------------


def pilot_sources(name: str):
    index = json.loads((PILOT / f"{name}.json").read_text(encoding="utf-8"))
    data = np.memmap(PILOT / f"{name}.bin", dtype=np.uint8, mode="r")
    fps = index["meta"]["fps"]
    for r in index["records"]:
        n = r["frames"] * frame_bytes(r["width"], r["height"])
        src = np.array(data[r["offset"]:r["offset"] + n])
        yield {"clip": r["clip"], "holdout_key": f"{name}/{r['clip']}", "w": r["width"],
               "h": r["height"], "fps": fps, "raw": src, "pilot_crfs": r["crfs"]}


def screen_sources():
    manifest = json.loads((SCREEN / "manifest.json").read_text(encoding="utf-8"))
    for v in manifest["videos"]:
        raw = np.fromfile(SCREEN / v["path"], np.uint8)
        yield {"clip": v["name"], "held_out": v["held_out"], "w": v["width"], "h": v["height"],
               "fps": v["fps"], "raw": raw}


def png_to_yuv(paths: list[Path]) -> np.ndarray:
    from PIL import Image
    first = Image.open(paths[0])
    w, h = first.size
    rgb = b"".join(np.array(Image.open(p).convert("RGB")).tobytes() for p in paths)
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-", "-vf", TO_YUV,
                          "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
                         input=rgb, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8)


def anim_sources():
    chosen = json.loads(COSMOS_LIST.read_text(encoding="utf-8"))
    for i, seg in enumerate(chosen["train_segments"]):
        raw = png_to_yuv([COSMOS / f"{f:05d}.png" for f in seg])
        yield {"clip": f"cosmos_{seg[0]:05d}", "held_out": i % 10 == 0, "w": 2048, "h": 858,
               "fps": 24.0, "raw": raw}


# --------------------------------------------------------------------------------------------
# set builders: each yields (record info, w, h, raw, [(arm, value)], low)
# --------------------------------------------------------------------------------------------


def plan_camera(name: str, source_set: str):
    davis = source_set == "davis"
    for s in pilot_sources(source_set):
        rng = random.Random(f"{name}/{s['clip']}")
        jobs = [(BASE, c) for c in s["pilot_crfs"]]
        if davis:
            jobs += [(arm, None) for arm in NEW for _ in range(2)]
        else:
            jobs += [(rng.choice(NEW), None) for _ in range(2)]
        yield s, jobs, None


def plan_davis360(name: str):
    for s in pilot_sources("davis"):
        rng = random.Random(f"{name}/{s['clip']}")
        s = dict(s, raw=resize(s["raw"], s["w"], s["h"], 640, 360), w=640, h=360)
        yield s, [(rng.choice(SIX), None) for _ in range(3)], None


def plan_copies(name: str, sources, copies: int, half: bool = False):
    for s in sources:
        rng = random.Random(f"{name}/{s['clip']}")
        if half:
            s = dict(s, raw=resize(s["raw"], s["w"], s["h"], s["w"] // 2, (s["h"] // 2) & ~1),
                     w=s["w"] // 2, h=(s["h"] // 2) & ~1)
        yield s, [(rng.choice(SIX), None) for _ in range(copies)], None


def plan_up(name: str, sources, copies):
    """Upscaler pairs: the source cropped to a multiple of 4, the input at half size."""
    for s in sources:
        rng = random.Random(f"{name}/{s['clip']}")
        w4, h4 = s["w"] & ~3, s["h"] & ~3
        if (w4, h4) != (s["w"], s["h"]):
            s = dict(s, raw=resize(s["raw"], s["w"], s["h"], w4, h4, w4, h4), w=w4, h=h4)
        arms = (SIX if copies == "six" else [rng.choice(SIX) for _ in range(copies)])
        yield s, [(arm, None) for arm in arms], (w4 // 2, h4 // 2)


SETS = {
    "davis_v2": lambda: plan_camera("davis_v2", "davis"),
    "vimeo4_v2": lambda: plan_camera("vimeo4_v2", "vimeo4"),
    "vimeo5_v2": lambda: plan_camera("vimeo5_v2", "vimeo5"),
    "davis360_v2": lambda: plan_davis360("davis360_v2"),
    "screen_v2": lambda: plan_copies("screen_v2", screen_sources(), 3),
    "anim_v2": lambda: plan_copies("anim_v2", anim_sources(), 3),
    "anim_half_v2": lambda: plan_copies("anim_half_v2", anim_sources(), 3, half=True),
    "up_davis": lambda: plan_up("up_davis", pilot_sources("davis"), "six"),
    "up_vimeo4": lambda: plan_up("up_vimeo4", pilot_sources("vimeo4"), 1),
    "up_vimeo5": lambda: plan_up("up_vimeo5", pilot_sources("vimeo5"), 1),
    "up_screen": lambda: plan_up("up_screen", screen_sources(), 3),
    "up_anim": lambda: plan_up("up_anim", anim_sources(), 3),
}


def build(name: str, out: Path, workers: int, batch: int, limit: int = 0) -> None:
    if hp.is_complete(out, name):
        print(f"{name}: already complete", flush=True)
        return
    started = time.time()
    writer = hp.PairWriter(out, name, {"plan": "docs/PLAN_hybrid.md amendments 1b, 1b-2",
                                       "label": "pairs.qp_level of each frame's mean slice QP"})
    pending: list = []
    count = 0

    def flush(pool):
        nonlocal count
        jobs = []
        for i, (s, arms, low) in enumerate(pending):
            for j, (arm, value) in enumerate(arms):
                jobs.append((i, s["raw"], s["w"], s["h"], arm, value, s["fps"], low,
                             f"{name}/{s['clip']}/{j}"))
        results: dict[int, list] = {i: [] for i in range(len(pending))}
        for key, decoded, version in pool.map(code, jobs):
            results[key].append((decoded, version))
        for i, (s, _, low) in enumerate(pending):
            got = results[i]
            info = {k: s[k] for k in ("clip", "holdout_key", "held_out") if k in s}
            writer.add(s["raw"], [d for d, _ in got], s["w"], s["h"],
                       [v["value"] for _, v in got], info, versions=[v for _, v in got], low=low)
            count += 1
        pending.clear()
        print(f"  {name}: {count} clips, {writer.offset / 1e9:.1f} GB, "
              f"{(time.time() - started) / 60:.0f} min", flush=True)

    with ProcessPoolExecutor(workers) as pool:
        for k, item in enumerate(SETS[name]()):
            if limit and k >= limit:
                break
            pending.append(item)
            if len(pending) >= batch:
                flush(pool)
        if pending:
            flush(pool)
    writer.close()
    print(f"{name}: done, {count} clips, {writer.offset / 1e9:.1f} GB", flush=True)


def anim_dev(out: Path) -> None:
    """The two animation development clips (amendment 1b): 96 frames each at 2048x858."""
    import hashlib
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads(COSMOS_LIST.read_text(encoding="utf-8"))
    videos = []
    for clip in chosen["dev_clips"]:
        name = f"cosmos_dev_{clip[0]:05d}"
        path = f"{name}_2048x858_24fps_{len(clip)}f.yuv"
        raw = png_to_yuv([COSMOS / f"{f:05d}.png" for f in clip])
        raw.tofile(out / path)
        videos.append({"name": name, "path": path, "width": 2048, "height": 858, "fps": 24.0,
                       "frames": len(clip), "sha256": hashlib.sha256(raw.tobytes()).hexdigest()})
    (out / "manifest.json").write_text(json.dumps({
        "set": "anim_dev", "plan": "docs/PLAN_hybrid.md amendment 1b",
        "use": "development only; never trained on, never in the final test",
        "preparation": TO_YUV, "videos": videos}, indent=1), encoding="utf-8")
    print(f"anim_dev: {len(videos)} clips", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anim-dev", type=Path, help="write the animation development clips here")
    ap.add_argument("--sets", default="", help=",".join(SETS))
    ap.add_argument("--out", type=Path, default=Path("D:/hybrid_pairs"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=0, help="clips per parallel batch (0: by set)")
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke tests)")
    args = ap.parse_args()
    if args.anim_dev:
        anim_dev(args.anim_dev)
    for name in filter(None, args.sets.split(",")):
        batch = args.batch or (1 if name in ("davis_v2", "up_davis") else 4
                               if name.startswith(("davis", "screen", "anim", "up_screen", "up_anim")) else 64)
        build(name, args.out, args.workers, batch, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
