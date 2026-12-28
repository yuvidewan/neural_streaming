"""Phase-2 development runs and verdicts (docs/PLAN_hybrid.md, amendments 1b and 1b-2): gates
H4 (the v2 filters on every base setting), H5 (temporal against spatial v2 trained again with the
calibration fix, `full_fix`) and the maps they need.

Commands, in the order they run:
  devsets   the development videos at 720 lines or less (the ladder's downscale): camera at 1280x720 and
            854x480, screen at 1280x720, animation at 1280x536
  anchors   plain streams of a base setting on a development set, 13 rate points (CRF or QP
            20..44), kept on disk and scored (PSNR, and VMAF NEG for the visual-tuning base)
  fit-map   a QP-to-level map for (model, base) on the 13 map-fitting clips, as in amendment 1a
  score     the hybrid on a development set: the anchor's own stream, the sender's rule (and,
            with --full, the 15-level search) with the exact integer model, and the real side
            message: an SEI NAL unit at every IDR frame and whenever the level changes in
            decode order (amendment 1b)
  verdict-h4, verdict-h5

All runs resume: finished points are kept in their JSON files.
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_pilot as pilot  # noqa: E402
from hybrid import fitting_clips, load_tables  # noqa: E402
from nvc.evaluation import fair  # noqa: E402
from nvc.hybrid import h264, sender  # noqa: E402
from nvc.hybrid import intfilter as qi  # noqa: E402
from nvc.hybrid.filter import LEVELS, OFF  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "p19_hybrid_phase2"
SCRATCH = Path("C:/hybrid_scratch/dev_v2")
SETS = {"camera1080": Path("C:/pilot_scratch/dev/manifest.json"),
        "camera720": SCRATCH / "camera720" / "manifest.json",
        "camera480": SCRATCH / "camera480" / "manifest.json",
        "screen720": SCRATCH / "screen720" / "manifest.json",
        "anim720": SCRATCH / "anim720" / "manifest.json",
        "screen": Path("C:/hybrid_scratch/screen/dev/manifest.json"),
        "anim": Path("C:/hybrid_scratch/anim_dev/manifest.json")}
# set of 720 lines or less -> (the set it is made from, width, height); screen and animation: docs/PLAN_more_savings.md, step 3
RUNGS = {"camera720": ("camera1080", 1280, 720), "camera480": ("camera1080", 854, 480),
         "screen720": ("screen", 1280, 720), "anim720": ("anim", 1280, 536)}
LADDER = "lanczos+accurate_rnd+full_chroma_int"
POINTS = tuple(range(20, 45, 2))                 # CRF or QP, 13 points
MAP_POINTS = tuple(range(18, 47, 2))             # amendment 1a's map-fitting range
BASES = ("x264_lowdelay", "x264_default", "x264_veryfast_lowdelay", "nvenc_lowlatency",
         "qsv_lowdelay", "x264_default_visual")
TRAINED = ("x264_lowdelay", "x264_default", "x264_veryfast_lowdelay", "nvenc_lowlatency")
MODELS = {"full": 1, "light": 2, "temporal": 3, "up_full": 4, "up_light": 5,  # SEI version nibble
          "pilot": 6,       # the phase-1 integer filter (gate H2), for the H4 pilot check
          "pilot_lsq": 7,   # the pilot fine-tuned with learned scales (decision of 2026-12-16)
          "full_fix": 8,    # full v2 trained again with the calibration fix (H5 baseline, 2026-12-19)
          "pilot_fix": 9,   # the pilot's H2 fine-tune again, calibrated with the fix (2026-12-21)
          "s3_a": 10, "s3_b": 10, "s3_c": 10,   # step 3 of docs/PLAN_more_savings.md: at most one can ship
          "light_fix": 11}  # light v2 trained again with the calibration fix (the same step)
SEI_UUID = bytes.fromhex("3280876646994a86a3477cb10812ce53")


def models_dir(model: str) -> Path:
    if model == "pilot":
        return Path("C:/hybrid_scratch/h2_int")
    if model == "pilot_lsq":
        return Path("C:/hybrid_scratch/h2_lsq")
    if model == "pilot_fix":
        return Path("C:/hybrid_scratch/h2_fix")
    if model.startswith("s3_"):
        return Path("C:/hybrid_scratch") / model
    return Path(f"C:/hybrid_scratch/v2_{model}")


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, default=float)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".gz":
        tmp.write_bytes(gzip.compress(text.encode("utf-8")))
    else:
        tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.is_file():
        return default
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def below_normal_priority() -> None:
    """CPU-heavy work next to a training run: Windows below-normal priority (children inherit)."""
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except AttributeError:
        pass


# --------------------------------------------------------------------------------------------
# the side message (amendment 1b)
# --------------------------------------------------------------------------------------------


def sei_nal(version: int, level: int, crc: int) -> bytes:
    """An Annex B user_data_unregistered SEI NAL unit: start code, NAL header (type 6),
    payload type 5, size, UUID, 1 byte (version << 4 | level, 15 = off), CRC-32, trailing
    bits; emulation prevention applied."""
    payload = SEI_UUID + bytes([(version & 15) << 4 | (level & 15)]) + crc.to_bytes(4, "big")
    rbsp = bytes([5, len(payload)]) + payload + b"\x80"
    out, zeros = bytearray(), 0
    for b in rbsp:
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return b"\x00\x00\x00\x01\x06" + bytes(out)


def side_bytes(pictures: list, levels: list[int], frames: list[np.ndarray], version: int) -> int:
    """Bytes of every SEI message the sender inserts: at each IDR picture and wherever the
    level differs from the previous access unit's, in decode order. `levels` and `frames`
    (flat decoded 4:2:0, for the CRC) are in display order, like `pictures`."""
    order = sorted(range(len(pictures)), key=lambda i: pictures[i].decode_index)
    total, last = 0, None
    seen_idr = set()
    for i in order:
        p = pictures[i]
        idr = p.slice_type == "I" and p.idr_period not in seen_idr
        seen_idr.add(p.idr_period)
        if idr or levels[i] != last:
            total += len(sei_nal(version, levels[i], zlib.crc32(frames[i].tobytes())))
        last = levels[i]
    return total


# --------------------------------------------------------------------------------------------
# development sets and anchors
# --------------------------------------------------------------------------------------------


def videos(set_name: str) -> list[fair.YuvVideo]:
    return fair.load_manifest(SETS[set_name])


def cmd_devsets(args) -> int:
    for rung in args.set or RUNGS:
        source, w, h = RUNGS[rung]
        folder = SCRATCH / rung
        folder.mkdir(parents=True, exist_ok=True)
        items = []
        for v in videos(source):
            path = f"{v.name}_{w}x{h}_{v.fps:g}fps_{v.frames}f.yuv"
            out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                                  "-pix_fmt", "yuv420p", "-s", f"{v.width}x{v.height}", "-i", str(v.path),
                                  "-vf", f"scale={w}:{h}:flags={LADDER}", "-pix_fmt", "yuv420p",
                                  "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
            (folder / path).write_bytes(out)
            items.append({"name": v.name, "path": path, "width": w, "height": h, "fps": v.fps,
                          "frames": v.frames, "sha256": hashlib.sha256(out).hexdigest()})
        write_json(folder / "manifest.json", {
            "set": rung, "plan": "docs/PLAN_hybrid.md amendment 1b (light filter development)",
            "preparation": f"the development videos of '{source}' with 'scale={w}:{h}:flags={LADDER}'",
            "videos": items})
        print(f"{rung}: {len(items)} videos", flush=True)
    return 0


def anchors_path(set_name: str) -> Path:
    return OUT / f"anchors_{set_name}.json"


def stream_path(set_name: str, clip: str, base: str, value: int) -> Path:
    return SCRATCH / "streams" / set_name / clip / f"{base}_{value}.264"


def vmaf_neg(reference: Path, distorted: np.ndarray, v: fair.YuvVideo) -> float:
    """VMAF NEG (vmaf_v0.6.1neg) of 4:2:0 frames (the first input) against the original (the
    second), at the original size; the mean over frames."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "vmaf.json"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{v.width}x{v.height}", "-r", f"{v.fps:g}", "-i", "-",
               "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{v.width}x{v.height}", "-r", f"{v.fps:g}",
               "-i", str(Path(reference).resolve()), "-lavfi",
               "[0:v][1:v]libvmaf=model=version=vmaf_v0.6.1neg:log_fmt=json:log_path=vmaf.json:n_threads=4",
               "-f", "null", "-"]
        subprocess.run(cmd, input=distorted.tobytes(), capture_output=True, check=True, cwd=tmp)
        return float(json.loads(log.read_text())["pooled_metrics"]["vmaf"]["mean"])


def cmd_anchors(args) -> int:
    below_normal_priority()
    path = anchors_path(args.set)
    data = read_json(path, {"set": args.set, "points": {}})
    for v in videos(args.set):
        for base in args.bases.split(","):
            arm = fair.ARMS[base]
            have = {p["value"] for p in data["points"].get(v.name, {}).get(base, [])}
            for value in POINTS:
                if value in have:
                    continue
                started = time.time()
                point = fair.encode_anchor(v, arm, value, stream_path(args.set, v.name, base, value),
                                           threads=args.threads)
                point["value"] = value
                if base == "x264_default_visual":
                    point["vmaf_neg"] = vmaf_neg(v.path, fair.decode_stream(
                        stream_path(args.set, v.name, base, value)), v)
                data["points"].setdefault(v.name, {}).setdefault(base, []).append(point)
                data["points"][v.name][base].sort(key=lambda p: p["value"])
                write_json(path, data)
                print(f"[{args.set}] {v.name} {base} {value}: {point['psnr_yuv']:.3f} dB "
                      f"{point['bpp']:.4f} bpp  {time.time() - started:.0f} s", flush=True)
    return 0


# --------------------------------------------------------------------------------------------
# the integer models
# --------------------------------------------------------------------------------------------


class IntModel:
    """An exported phase-2 integer model on the GPU (exact int8 matrix-product path)."""

    def __init__(self, model: str, device) -> None:
        self.name, self.device = model, device
        self.tables = load_tables(models_dir(model) / "int_tables.npz")
        self.tt = qi.tables_to_torch(self.tables, device)
        self.temporal = bool(self.tables["config"].get("temporal"))
        self.up = bool(self.tables["config"].get("up"))
        self.version = MODELS[model]

    def run(self, planes, levels: list[int], prev=None):
        """uint8 planes [1, 1, ., .] (y, u, v) -> candidate planes for `levels` [k, 1, ., .]."""
        k = len(levels)
        lv = torch.tensor(levels, device=self.device)
        x = [p.expand(k, -1, -1, -1) for p in planes]
        pv = None if prev is None else [p.expand(k, -1, -1, -1) for p in prev]
        positions = (x[0].shape[-2] // (2 if self.up else 4)) * (x[0].shape[-1] // (2 if self.up else 4))
        chunk = max(1, min(16, 1_000_000 // positions))      # about 1 GB of int64 per tensor
        outs = []
        for i in range(0, k, chunk):
            outs.append(qi.int_forward_torch(self.tt, *[t[i:i + chunk] for t in x], lv[i:i + chunk],
                                             prev=None if pv is None else [t[i:i + chunk] for t in pv],
                                             int8=True))
        return [torch.cat([o[j] for o in outs]) for j in range(3)]


def plane_tensors(planes, f, device):
    return tuple(torch.from_numpy(np.ascontiguousarray(p[f])).to(device)[None, None] for p in planes)


def previous_index(pictures, f: int) -> int:
    """The previous frame in display order, or the frame itself at the first frame and at IDR
    frames (amendment 1b)."""
    if f == 0:
        return 0
    first_of_period = pictures[f].idr_period != pictures[f - 1].idr_period
    return f if first_of_period else f - 1


def score_frame(model: IntModel, src_t, dec_t, levels: list[int], prev_t=None):
    """PSNR of each candidate level and of "off" (the decoded frame, or for the upscaler the
    integer bilinear upscale), and the candidates' planes."""
    from nvc.hybrid.filter import _plane_psnr, bilinear2x_int
    out = model.run(dec_t, levels, prev_t)
    off = [bilinear2x_int(p).to(torch.uint8) for p in dec_t] if model.up else list(dec_t)
    cand = [torch.cat([o, d], 0) for o, d in zip(out, off)]
    k = len(levels) + 1
    psnr = torch.stack([_plane_psnr(s.expand(k, -1, -1, -1), c) for s, c in zip(src_t, cand)], 1)
    return cand, psnr


# --------------------------------------------------------------------------------------------
# maps (amendment 1a procedure, per base and model)
# --------------------------------------------------------------------------------------------


def map_stream(base: str, clip: str, value: int, raw: np.ndarray, w: int, h: int, half: bool):
    """Encode (cached) a map-fitting clip with a base setting: (stream bytes, decoded flat)."""
    tag = "half" if half else "full"
    path = SCRATCH / "map_streams" / base / f"{clip}_{tag}_{value}.264"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        arm = fair.ARMS[base]
        frames = raw.size // (w * h * 3 // 2)
        stream = fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                             "-r", f"{pilot.DAVIS_FPS:g}", "-i", "-", "-frames:v", str(frames),
                             *arm.arguments(value), *(["-threads", "4"] if arm.encoder == "libx264" else []),
                             "-pix_fmt", "yuv420p", "-f", arm.muxer, "-"], raw.tobytes())
        path.write_bytes(stream)
    stream = path.read_bytes()
    decoded = np.frombuffer(fair._pipe(["-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt",
                                        "yuv420p", "-"], stream), dtype=np.uint8)
    return stream, decoded


def downscale2(raw: np.ndarray, w: int, h: int) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-i", "-",
                          "-vf", f"scale={w // 2}:{h // 2}:flags={LADDER}", "-pix_fmt", "yuv420p",
                          "-f", "rawvideo", "-"], input=raw.tobytes(), capture_output=True,
                         check=True).stdout
    return np.frombuffer(out, np.uint8)


def crop4(raw: np.ndarray, w: int, h: int) -> tuple[np.ndarray, int, int]:
    """Top-left crop of flat 4:2:0 frames to sides divisible by 4 (the upscaler's input)."""
    w4, h4 = w & ~3, h & ~3
    if (w4, h4) == (w, h):
        return raw, w, h
    y, u, v = fair.split_planes(raw, w, h)
    parts = [y[:, :h4, :w4], u[:, :h4 // 2, :w4 // 2], v[:, :h4 // 2, :w4 // 2]]
    n = y.shape[0]
    return np.concatenate([p.reshape(n, -1) for p in parts], 1).ravel(), w4, h4


def map_path(model: str, base: str) -> Path:
    return REPO / "configs" / f"hybrid_v2_map_{model}_{base}.json"


def cmd_fit_map(args) -> int:
    device = torch.device("cuda")
    model = IntModel(args.model, device)
    observations, per_clip = [], {}
    for clip in fitting_clips()[:args.limit or None]:
        raw, w, h = pilot.davis_sequence(clip)
        if model.up:
            raw, w, h = crop4(raw, w, h)
            coded_raw, cw, ch = downscale2(raw, w, h), w // 2, h // 2
        else:
            coded_raw, cw, ch = raw, w, h
        src = fair.split_planes(raw, w, h)
        per_clip[clip] = {}
        for value in MAP_POINTS[:args.limit or None]:
            stream, decoded = map_stream(args.base, clip, value, coded_raw, cw, ch, model.up)
            pictures = h264.parse_stream(stream)
            dec = fair.split_planes(decoded, cw, ch)
            choices = []
            for f in range(len(pictures)):
                prev = None
                if model.temporal:
                    prev = plane_tensors(dec, previous_index(pictures, f), device)
                _, psnr = score_frame(model, plane_tensors(src, f, device),
                                      plane_tensors(dec, f, device), list(range(LEVELS)), prev)
                scores = {lv: sender.weighted(psnr[lv]) for lv in range(LEVELS)}
                scores[OFF] = sender.weighted(psnr[LEVELS])
                choices.append(sender.pick(scores))
            qps = [p.qp for p in pictures]
            observations += list(zip(qps, choices))
            per_clip[clip][value] = {"qp": qps, "choice": choices}
            print(f"[{args.model}/{args.base}] {clip} {value}: levels {sorted(set(choices))}", flush=True)
    fit = sender.fit_map(observations)
    write_json(args.out or map_path(args.model, args.base), {
        "_comment": "QP-to-level map (docs/PLAN_hybrid.md amendments 1a, 1b, 1b-2), fitted on "
                    "the 13 map-fitting clips; never on development or test video",
        "model": args.model, "base": args.base, "half_size": model.up, "clips": list(per_clip),
        "values": list(MAP_POINTS), "frames": len(observations),
        "off_frames": sum(c == OFF for _, c in observations), **fit})
    print("map:", fit["map"], flush=True)
    return 0


# --------------------------------------------------------------------------------------------
# scoring the hybrid on a development set
# --------------------------------------------------------------------------------------------


def score_path(model: str, base: str, set_name: str) -> Path:
    return OUT / "scores" / f"{model}_{base}_{set_name}.json.gz"


def cmd_score(args) -> int:
    device = torch.device("cuda")
    model = IntModel(args.model, device)
    if model.up:
        raise SystemExit("the upscaler is scored by the resolution-mode run (gate H7)")
    table = sender.load_map(args.map or map_path(args.model, args.base))
    anchors = read_json(anchors_path(args.set))["points"]
    path = args.out or score_path(args.model, args.base, args.set)
    results = read_json(path, {"model": args.model, "base": args.base, "set": args.set,
                               "map": str(map_path(args.model, args.base)), "full": args.full,
                               "points": {}})
    for v in videos(args.set)[:args.limit or None]:
        if v.name not in anchors:
            continue
        source = fair.read_yuv(v)
        src = fair.split_planes(source, v.width, v.height)
        done = {p["value"] for p in results["points"].get(v.name, [])}
        for anchor in anchors[v.name].get(args.base, [])[:args.limit or None]:
            value = anchor["value"]
            if value in done:
                continue
            started = time.time()
            spath = stream_path(args.set, v.name, args.base, value)
            stream = spath.read_bytes()
            decoded = fair.decode_stream(spath)
            if hashlib.sha256(decoded.tobytes()).hexdigest() != anchor["decoded_sha256"]:
                raise RuntimeError(f"{spath} does not decode to the anchor's frames")
            pictures = h264.parse_stream(stream)
            dec = fair.split_planes(decoded, v.width, v.height)
            flat = decoded.reshape(v.frames, -1)
            outs = {k: [p.copy() for p in dec] for k in (("rule", "full") if args.full else ("rule",))}
            frames, choice = [], {k: [] for k in outs}
            for f in range(v.frames):
                prev = None
                if model.temporal:
                    prev = plane_tensors(dec, previous_index(pictures, f), device)
                predicted = sender.predicted_level(table, pictures[f].qp)
                tried = sender.candidates(predicted)
                levels = list(range(LEVELS)) if args.full else tried
                cand, psnr = score_frame(model, plane_tensors(src, f, device),
                                         plane_tensors(dec, f, device), levels, prev)
                scores = {lv: sender.weighted(psnr[i]) for i, lv in enumerate(levels)}
                scores[OFF] = sender.weighted(psnr[len(levels)])
                picks = {"rule": sender.pick({**{lv: scores[lv] for lv in tried}, OFF: scores[OFF]})}
                if args.full:
                    picks["full"] = sender.pick(scores)
                for key, level in picks.items():
                    choice[key].append(level)
                    if level != OFF:
                        i = levels.index(level)
                        for o, c in zip(outs[key], cand):
                            o[f] = c[i, 0].cpu().numpy()
                frames.append({"qp": pictures[f].qp, "predicted": predicted, **picks})
            point = {"value": value, "bytes": len(stream), "frames": frames}
            for key in outs:
                side = side_bytes(pictures, choice[key], list(flat), model.version)
                bits = (len(stream) + side) * 8
                n = outs[key][0].shape[0]
                out_flat = np.concatenate([p.reshape(n, -1) for p in outs[key]], 1).ravel()
                point[key] = {"side_bytes": side, "bpp": bits / (v.width * v.height * v.frames),
                              **fair.score_yuv(source, out_flat, v.width, v.height)}
                if args.base == "x264_default_visual" and key == "rule":
                    point[key]["vmaf_neg"] = vmaf_neg(v.path, out_flat, v)
            results["points"].setdefault(v.name, []).append(point)
            results["points"][v.name].sort(key=lambda p: p["value"])
            write_json(path, results)
            print(f"[{args.model}/{args.base}/{args.set}] {v.name} {value}: anchor "
                  f"{anchor['psnr_yuv']:.3f}  rule {point['rule']['psnr_yuv']:.3f} "
                  f"(+{point['rule']['side_bytes']} B side)  {time.time() - started:.0f} s", flush=True)
    return 0


# --------------------------------------------------------------------------------------------
# verdicts
# --------------------------------------------------------------------------------------------


def bd_rates(model: str, base: str, set_name: str, key: str = "rule",
             metric: str = "psnr_yuv") -> dict[str, float]:
    anchors = read_json(anchors_path(set_name))["points"]
    scores = read_json(score_path(model, base, set_name))
    if scores is None:
        raise SystemExit(f"no scores for {model}/{base}/{set_name}")
    per_video = {}
    for name, points in scores["points"].items():
        if len(points) != len(POINTS):
            raise SystemExit(f"{model}/{base}/{set_name}/{name}: {len(points)} of {len(POINTS)} points")
        anchor_curve = fair.curve_of(anchors[name][base], metric)
        test_curve = fair.curve_of([p[key] for p in points], metric)
        band = fair.streaming_band(test_curve) if metric == "psnr_yuv" else None
        per_video[name] = fair.compare(anchor_curve, test_curve, band=band)["bd_rate"]
    return per_video


H4_CAMERA = {"x264_lowdelay": -8.0, "x264_default": -5.0, "x264_veryfast_lowdelay": -5.0,
             "nvenc_lowlatency": -5.0, "qsv_lowdelay": -3.0}


def mean(xs) -> float:
    xs = list(xs)
    return float(sum(xs) / len(xs))


def cmd_verdict_h4(args) -> int:
    report: dict[str, Any] = {"bars": {"camera": H4_CAMERA, "screen_animation": "mean <= -3%, "
                              "no clip worse than 0%, on each trained base",
                              "vmaf_neg": "mean <= 0% (x264 default visual tuning)",
                              "light": "720p and 480p, x264 low-delay: mean <= -4%, every video <= -1%"},
                              "results": {}, "failed": []}
    lines = []
    for base, bar in H4_CAMERA.items():
        per = bd_rates("full", base, "camera1080")
        ok = mean(per.values()) <= bar
        report["results"][f"camera/{base}"] = {"per_video": per, "mean": mean(per.values()),
                                               "bar": bar, "passed": ok}
        lines.append(f"  camera {base:24s} mean {mean(per.values()):+6.2f}% (bar {bar:+.1f}%)  "
                     f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            report["failed"].append(f"camera/{base}")
    for content in ("screen", "anim"):
        for base in TRAINED + ("qsv_lowdelay",):
            per = bd_rates("full", base, content)
            ok = mean(per.values()) <= -3.0 and max(per.values()) <= 0.0
            counts = base in TRAINED
            report["results"][f"{content}/{base}"] = {"per_video": per, "mean": mean(per.values()),
                                                      "worst": max(per.values()), "counts": counts,
                                                      "passed": ok}
            lines.append(f"  {content:6s} {base:24s} mean {mean(per.values()):+6.2f}% worst "
                         f"{max(per.values()):+6.2f}%  {('PASS' if ok else 'FAIL') if counts else 'reported'}")
            if counts and not ok:
                report["failed"].append(f"{content}/{base}")
    per = bd_rates("full", "x264_default_visual", "camera1080", metric="vmaf_neg")
    ok = mean(per.values()) <= 0.0
    report["results"]["vmaf_neg"] = {"per_video": per, "mean": mean(per.values()), "passed": ok}
    lines.append(f"  VMAF NEG (x264 default visual)    mean {mean(per.values()):+6.2f}%  "
                 f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        report["failed"].append("vmaf_neg")
    light = {**{f"720p/{k}": x for k, x in bd_rates("light", "x264_lowdelay", "camera720").items()},
             **{f"480p/{k}": x for k, x in bd_rates("light", "x264_lowdelay", "camera480").items()}}
    ok = mean(light.values()) <= -4.0 and max(light.values()) <= -1.0
    report["results"]["light"] = {"per_video": light, "mean": mean(light.values()),
                                  "worst": max(light.values()), "passed": ok}
    lines.append(f"  light 720p+480p x264 low-delay    mean {mean(light.values()):+6.2f}% worst "
                 f"{max(light.values()):+6.2f}%  {'PASS' if ok else 'FAIL'}")
    if not ok:
        report["failed"].append("light")
    report["passed"] = not report["failed"]
    text = f"GATE H4: {'PASSED' if report['passed'] else 'FAILED (' + ', '.join(report['failed']) + ')'}\n" \
        + "\n".join(lines)
    print(text)
    write_json(OUT / "h4_verdict.json", report)
    (OUT / "h4_verdict.txt").write_text(text + "\n", encoding="utf-8")
    return 0


PILOT_H2_RULE = -6.21     # gate H2: the pilot's integer filter, sender rule, camera x264 low-delay
V2_ONLY = ("x264_default", "x264_veryfast_lowdelay", "nvenc_lowlatency")


def cmd_compare_pilot(args) -> int:
    """The H4 pilot check (docs/PLAN_hybrid.md, decision of 2026-12-14): the pilot's integer
    filter against full v2 on every camera and screen setting of gate H4, same tool and rule."""
    if args.check:
        x = mean(bd_rates("pilot", "x264_lowdelay", "camera1080").values())
        ok = abs(x - PILOT_H2_RULE) <= 0.5
        print(f"pilot check: camera x264 low-delay {x:+.2f}% here vs {PILOT_H2_RULE:+.2f}% at gate H2 "
              f"-> {'OK' if ok else 'STOP: more than 0.5 points apart'}", flush=True)
        return 0 if ok else 1
    report: dict[str, Any] = {"settings": {}}
    lines, diff = [], {}
    for set_name, bases in (("camera1080", tuple(H4_CAMERA)), ("screen", TRAINED + ("qsv_lowdelay",))):
        for base in bases:
            v2, pl = bd_rates("full", base, set_name), bd_rates("pilot", base, set_name)
            mv, mp = mean(v2.values()), mean(pl.values())
            kept = "pilot" if mp < mv else "full v2"
            diff[(set_name, base)] = mp - mv
            report["settings"][f"{set_name}/{base}"] = {"full_v2": v2, "pilot": pl, "mean_full_v2": mv,
                                                        "mean_pilot": mp, "pilot_minus_v2": mp - mv,
                                                        "kept": kept}
            lines.append(f"  {set_name:10s} {base:24s} full v2 {mv:+6.2f}%  pilot {mp:+6.2f}%  "
                         f"pilot - v2 {mp - mv:+6.2f}  kept: {kept}")
    cam = {b: diff[("camera1080", b)] for b in TRAINED}
    if all(d <= -0.5 for d in cam.values()):
        reading = "(a) the pilot is ahead by 0.5 points or more on every trained camera base, " \
                  "including the three only v2 trained on: the recipe is the likelier cause"
    elif cam["x264_lowdelay"] <= -0.5 and all(cam[b] >= -0.5 for b in V2_ONLY):
        reading = "(b) v2 is level with or ahead of the pilot on the bases only it trained on and " \
                  "behind on x264 low-delay: training on many bases paid off there and cost on low-delay"
    else:
        reading = "mixed: neither (a) nor (b)"
    scr = all(diff[("screen", b)] <= 0.5 for b in TRAINED)
    screen_reading = ("(c) holds: the pilot, never trained on screen, is within 0.5 points of v2 or ahead "
                      "on every trained base" if scr else "(c) does not hold: v2's screen batches bought "
                      "more than 0.5 points on at least one trained base")
    report["camera_reading"], report["screen_reading"] = reading, screen_reading
    text = "H4 PILOT CHECK (BD-rate vs the same base, sender rule, real SEI bytes)\n" + "\n".join(lines) \
        + f"\n  camera: {reading}\n  screen: {screen_reading}"
    print(text)
    write_json(OUT / "h4_pilot_check.json", report)
    (OUT / "h4_pilot_check.txt").write_text(text + "\n", encoding="utf-8")
    return 0


LSQ_BAR_DB = 0.3921 + (0.4712 - 0.3921) / 2   # H2's best integer gain plus half the gap to float


def samples_differ_on_real_frames(model: str) -> int:
    """Exported tables on 3 real frames: NumPy reference against the GPU path, samples that
    differ (0 means exact)."""
    tables = load_tables(models_dir(model) / "int_tables.npz")
    tt = qi.tables_to_torch(tables, torch.device("cuda"))
    raw, w, h = pilot.davis_sequence(fitting_clips()[0])
    planes = fair.split_planes(raw, w, h)
    bad = 0
    for f, level in ((0, 0), (5, 7), (10, LEVELS - 1)):
        y, u, v = (np.ascontiguousarray(p[f]) for p in planes)
        ref = qi.int_forward_numpy(tables, y, u, v, level)
        got = qi.int_forward_torch(tt, *(torch.from_numpy(p).cuda()[None, None] for p in (y, u, v)),
                                   torch.tensor([level], device="cuda"), int8=True)
        bad += sum(int((np.asarray(r) != g[0, 0].cpu().numpy()).sum()) for r, g in zip(ref, got))
    return bad


def cmd_lsq_gate(args) -> int:
    """The learned-scales check (decision of 2026-12-16): the best held-out integer gain must
    win back at least half of the gap between gate H2's integer filter and the float pilot; the
    exported tables must also be exact (NumPy reference = the GPU path) on real frames."""
    state = json.loads((models_dir("pilot_lsq") / "state.json").read_text(encoding="utf-8"))
    best = float(state["best"])
    ok = best >= LSQ_BAR_DB
    bad = samples_differ_on_real_frames("pilot_lsq")
    print(f"learned-scales check: best held-out integer gain {best:+.4f} dB (bar {LSQ_BAR_DB:+.4f}, "
          f"gate H2 +0.3921, float +0.4712) -> {'PASS' if ok else 'FAIL'}; exactness on 3 real "
          f"frames: {bad} samples differ", flush=True)
    return 0 if ok and bad == 0 else 1


def cmd_compare_lsq(args) -> int:
    """Camera, all five bases: full v2, the pilot and the pilot with learned scales; the model
    with the lowest mean is kept for each base (gate H4's failure action); bars are reported."""
    report: dict[str, Any] = {"bases": {}}
    lines = []
    for base, bar in H4_CAMERA.items():
        means = {m: mean(bd_rates(m, base, "camera1080").values()) for m in ("full", "pilot", "pilot_lsq")}
        per = bd_rates("pilot_lsq", base, "camera1080")
        kept = min(means, key=means.get)
        report["bases"][base] = {"means": means, "pilot_lsq_per_video": per, "kept": kept, "bar": bar,
                                 "kept_meets_bar": means[kept] <= bar}
        lines.append(f"  camera {base:24s} full v2 {means['full']:+6.2f}%  pilot {means['pilot']:+6.2f}%  "
                     f"learned scales {means['pilot_lsq']:+6.2f}% (worst {max(per.values()):+6.2f}%)  kept: "
                     f"{kept}  bar {bar:+.1f}% {'met' if means[kept] <= bar else 'missed'}")
    text = "LEARNED-SCALES CAMERA CHECK (BD-rate vs the same base, sender rule, real SEI bytes)\n" \
        + "\n".join(lines)
    print(text)
    write_json(OUT / "lsq_camera.json", report)
    (OUT / "lsq_camera.txt").write_text(text + "\n", encoding="utf-8")
    return 0


def cmd_fix_check(args) -> int:
    """The pilot fine-tuned again with the calibration fix (decision of 2026-12-21): its best
    held-out integer gain, reported against gate H2's (+0.3921), the float pilot (+0.4712) and
    the learned-scales check's bar; no bar here, the camera score decides. The exported tables
    must be exact (NumPy reference = the GPU path) on real frames, or the chain stops."""
    state = json.loads((models_dir("pilot_fix") / "state.json").read_text(encoding="utf-8"))
    best = float(state["best"])
    bad = samples_differ_on_real_frames("pilot_fix")
    print(f"pilot with the calibration fix: best held-out integer gain {best:+.4f} dB (gate H2 "
          f"+0.3921, float +0.4712, learned-scales bar {LSQ_BAR_DB:+.4f}, which learned scales "
          f"missed at +0.4270); exactness on 3 real frames: {bad} samples differ", flush=True)
    return 0 if bad == 0 else 1


FIX_AHEAD = 0.5   # points; the H4 pilot check's "ahead" (fixed before the result, 2026-12-21)


def cmd_compare_fix(args) -> int:
    """Camera x264 low-delay, both with their own fitted map: the shipped pilot (gate H2) and
    the pilot fine-tuned with the calibration fix. Fixed before the result (2026-12-21): worth
    taking further (the other camera bases, bit-exactness on both GPUs, then the user's decision)
    if its mean is at least 0.5 points better; per video reported."""
    old, new = (bd_rates(m, "x264_lowdelay", "camera1080") for m in ("pilot", "pilot_fix"))
    mo, mn = mean(old.values()), mean(new.values())
    ahead = mo - mn
    ok = ahead >= FIX_AHEAD
    lines = [f"  camera x264 low-delay: shipped pilot {mo:+.2f}%  pilot with the fix {mn:+.2f}%  "
             f"({ahead:+.2f} points; worth taking further at +{FIX_AHEAD} or more: "
             f"{'YES' if ok else 'NO'})  [gate H4 bar {H4_CAMERA['x264_lowdelay']:+.1f}%, float pilot "
             f"-8.03% at gate H1]"]
    for name in sorted(new):
        lines.append(f"    {name:24s} shipped {old[name]:+6.2f}%  with the fix {new[name]:+6.2f}%  "
                     f"({old[name] - new[name]:+.2f})")
    text = "PILOT WITH THE CALIBRATION FIX (BD-rate vs x264 low-delay, sender rule, real SEI bytes)\n" \
        + "\n".join(lines)
    print(text)
    write_json(OUT / "pilot_fix_camera.json", {"shipped": old, "fix": new, "mean_shipped": mo,
                                               "mean_fix": mn, "points_ahead": ahead,
                                               "take_further": ok})
    (OUT / "pilot_fix_camera.txt").write_text(text + "\n", encoding="utf-8")
    return 0


H5_BASELINE = "full_fix"
H5_MAIN_MISSED = 3   # exit code of h5-main when the main bar is missed


def cmd_h5_main(args) -> int:
    """Gate H5's main bar alone (decision of 2026-12-21): the temporal filter at least 1.5
    points better than spatial v2 with the fix on the x264 low-delay camera mean. H5 needs every
    bar, so a miss here fails it whatever the others say, and they are not scored; the verdict
    is written and the exit code is 3. Met: exit 0, and the chain scores the other bars."""
    spatial = bd_rates(H5_BASELINE, "x264_lowdelay", "camera1080")
    temp = bd_rates("temporal", "x264_lowdelay", "camera1080")
    shipped = bd_rates("full", "x264_lowdelay", "camera1080")
    gain = mean(spatial.values()) - mean(temp.values())
    line = (f"  camera x264 low-delay: temporal {mean(temp.values()):+.2f}% vs spatial with the fix "
            f"{mean(spatial.values()):+.2f}% ({gain:+.2f} points, bar +1.5)  "
            f"{'met' if gain >= 1.5 else 'MISSED'}   (shipped full v2 {mean(shipped.values()):+.2f}%)")
    print(line, flush=True)
    if gain >= 1.5:
        return 0
    lines = [line] + [f"    {n:24s} shipped {shipped[n]:+6.2f}%  spatial with the fix {spatial[n]:+6.2f}%  "
                      f"temporal {temp[n]:+6.2f}%" for n in sorted(temp)]
    lines.append("  the other bars were not scored: H5 needs every bar, so they cannot change the "
                 "result (decision of 2026-12-21)")
    text = "GATE H5: FAILED (camera gain) (baseline: spatial v2 with the fix)\n" + "\n".join(lines)
    print(text)
    write_json(OUT / "h5_verdict.json", {"baseline": H5_BASELINE, "failed": ["camera gain"],
                                         "passed": False, "main_bar_only": True, "lines": lines})
    (OUT / "h5_verdict.txt").write_text(text + "\n", encoding="utf-8")
    return H5_MAIN_MISSED


def cmd_verdict_h5(args) -> int:
    """Gate H5, bars unchanged: the temporal filter against spatial v2 trained with the same
    recipe, the calibration fix of 2026-12-19 included (`full_fix`). The user chose this
    baseline on 2026-12-19: shipped full v2 was trained without the fix, so a win against it
    could come from the fix rather than from the previous frame. Shipped full v2 is reported
    beside them, and so is what the fix alone is worth to the spatial filter."""
    lines, failed = [], []
    spatial = bd_rates(H5_BASELINE, "x264_lowdelay", "camera1080")
    temp = bd_rates("temporal", "x264_lowdelay", "camera1080")
    shipped = bd_rates("full", "x264_lowdelay", "camera1080")
    gain = mean(spatial.values()) - mean(temp.values())
    ok = gain >= 1.5
    lines.append(f"  camera x264 low-delay: temporal {mean(temp.values()):+.2f}% vs spatial with the "
                 f"fix {mean(spatial.values()):+.2f}% ({gain:+.2f} points, bar +1.5)  "
                 f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        failed.append("camera gain")
    for base in TRAINED:
        for content in ("camera1080", "screen", "anim"):
            a = mean(bd_rates(H5_BASELINE, base, content).values())
            b = mean(bd_rates("temporal", base, content).values())
            s = mean(bd_rates("full", base, content).values())
            worse = b > a
            lines.append(f"  {content:10s} {base:24s} spatial with the fix {a:+6.2f}%  temporal "
                         f"{b:+6.2f}%  {'WORSE' if worse else 'ok'}   (shipped full v2 {s:+6.2f}%)")
            if worse:
                failed.append(f"{content}/{base}")
    lines.append(f"  reported: camera x264 low-delay, shipped full v2 {mean(shipped.values()):+.2f}%, "
                 f"spatial with the fix {mean(spatial.values()):+.2f}%, temporal "
                 f"{mean(temp.values()):+.2f}%")
    for name in sorted(temp):
        lines.append(f"    {name:24s} shipped {shipped[name]:+6.2f}%  spatial with the fix "
                     f"{spatial[name]:+6.2f}%  temporal {temp[name]:+6.2f}%")
    text = (f"GATE H5: {'PASSED' if not failed else 'FAILED (' + ', '.join(failed) + ')'} "
            f"(baseline: spatial v2 with the fix; gate H3 with the temporal filter is checked in "
            f"the H3 rerun)\n" + "\n".join(lines))
    print(text)
    write_json(OUT / "h5_verdict.json", {"baseline": H5_BASELINE, "failed": failed,
                                         "passed": not failed, "lines": lines})
    (OUT / "h5_verdict.txt").write_text(text + "\n", encoding="utf-8")
    return 0


# --------------------------------------------------------------------------------------------
# gate H7: the resolution mode (amendment 1b-2)
# --------------------------------------------------------------------------------------------

H7_SETS = {"camera1080": ("full", "up_full"), "screen": ("full", "up_full"),
           "anim": ("full", "up_full"), "camera720": ("light", "up_light")}


def code_stream(base: str, raw: np.ndarray, w: int, h: int, fps: float, value: int,
                path: Path) -> tuple[bytes, np.ndarray]:
    """Encode (cached on disk) flat 4:2:0 frames with a base setting: (stream, decoded flat)."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        arm = fair.ARMS[base]
        frames = raw.size // (w * h * 3 // 2)
        stream = fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                             "-r", f"{fps:g}", "-i", "-", "-frames:v", str(frames),
                             *arm.arguments(value), *(["-threads", "4"] if arm.encoder == "libx264" else []),
                             "-pix_fmt", "yuv420p", "-f", arm.muxer, "-"], raw.tobytes())
        path.write_bytes(stream)
    stream = path.read_bytes()
    decoded = np.frombuffer(fair._pipe(["-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt",
                                        "yuv420p", "-"], stream), dtype=np.uint8)
    return stream, decoded


def bicubic_up(raw: np.ndarray, w: int, h: int) -> np.ndarray:
    """A player's plain 2x upscale (bicubic), 4:2:0 in and out."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-i", "-",
                          "-vf", f"scale={2 * w}:{2 * h}:flags=bicubic", "-pix_fmt", "yuv420p",
                          "-f", "rawvideo", "-"], input=raw.tobytes(), capture_output=True,
                         check=True).stdout
    return np.frombuffer(out, np.uint8)


def apply_rule(model: IntModel, table: list[int], src, dec, pictures, device) -> tuple[list, list]:
    """The sender's rule on every frame of a decoded stream: candidates around the mapped
    level and "off"; returns (output planes [y, u, v] as uint8 arrays at the output size,
    the level of every frame in display order)."""
    n = len(pictures)
    outs = None
    levels = []
    for f in range(n):
        prev = plane_tensors(dec, previous_index(pictures, f), device) if model.temporal else None
        tried = sender.candidates(sender.predicted_level(table, pictures[f].qp))
        cand, psnr = score_frame(model, plane_tensors(src, f, device), plane_tensors(dec, f, device),
                                 tried, prev)
        scores = {lv: sender.weighted(psnr[i]) for i, lv in enumerate(tried)}
        scores[OFF] = sender.weighted(psnr[len(tried)])
        level = sender.pick(scores)
        i = tried.index(level) if level != OFF else len(tried)
        frame = [c[i, 0].cpu().numpy() for c in cand]
        if outs is None:
            outs = [np.empty((n, *p.shape), np.uint8) for p in frame]
        for o, p in zip(outs, frame):
            o[f] = p
        levels.append(level)
    return outs, levels


def weighted_sse(src_planes, out_planes) -> float:
    """D of the mode decision: (6 MSE_Y + MSE_U + MSE_V) / 8 times the luma samples."""
    mse = [float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
           for a, b in zip(src_planes, out_planes)]
    return (6 * mse[0] + mse[1] + mse[2]) / 8 * src_planes[0].size


def h264_lambda(qp: float) -> float:
    return 0.85 * 2.0 ** ((qp - 12.0) / 3.0)


def segments(v: fair.YuvVideo) -> list[tuple[int, int]]:
    """2 s segments (the last one shorter), each coded from an IDR frame."""
    length = max(1, int(round(2.0 * v.fps)))
    return [(a, min(a + length, v.frames)) for a in range(0, v.frames, length)]


def h7_path(set_name: str, base: str) -> Path:
    return OUT / "h7" / f"{set_name}_{base}.json.gz"


def cmd_h7(args) -> int:
    """One development set, one base: for every clip and rate point, the four curves
    M1 (the resolution mode), M0 (the filter alone), A1 (plain H.264) and A2 (plain H.264
    with the same switching and a bicubic upscale)."""
    device = torch.device("cuda")
    filt_name, up_name = H7_SETS[args.set]
    filt, up = IntModel(filt_name, device), IntModel(up_name, device)
    filt_map = sender.load_map(map_path(filt_name, args.base))
    up_map = sender.load_map(map_path(up_name, args.base))
    path = h7_path(args.set, args.base)
    results = read_json(path, {"set": args.set, "base": args.base, "filter": filt_name,
                               "upscaler": up_name, "points": {}})
    for v in videos(args.set):
        raw, w, h = crop4(fair.read_yuv(v), v.width, v.height)
        frame = w * h * 3 // 2
        done = {p["value"] for p in results["points"].get(v.name, [])}
        for value in POINTS:
            if value in done:
                continue
            started = time.time()
            curves = {k: {"bytes": 0, "side": 0, "frames": []} for k in ("M1", "M0", "A1", "A2")}
            outs = {k: [] for k in curves}
            seg_info = []
            for a, b in segments(v):
                seg = raw[a * frame:b * frame]
                src = fair.split_planes(seg, w, h)
                folder = SCRATCH / "h7_streams" / args.set / v.name
                s_full, d_full = code_stream(args.base, seg, w, h, v.fps, value,
                                             folder / f"{args.base}_{a}_full_{value}.264")
                half = downscale2(seg, w, h)
                s_half, d_half = code_stream(args.base, half, w // 2, h // 2, v.fps, value,
                                             folder / f"{args.base}_{a}_half_{value}.264")
                p_full, p_half = h264.parse_stream(s_full), h264.parse_stream(s_half)
                dec_full = fair.split_planes(d_full, w, h)
                dec_half = fair.split_planes(d_half, w // 2, h // 2)
                f_out, f_lv = apply_rule(filt, filt_map, src, dec_full, p_full, device)
                u_out, u_lv = apply_rule(up, up_map, src, dec_half, p_half, device)
                f_side = side_bytes(p_full, f_lv, list(d_full.reshape(b - a, -1)), filt.version)
                u_side = side_bytes(p_half, u_lv, list(d_half.reshape(b - a, -1)), up.version)
                bic = fair.split_planes(bicubic_up(d_half, w // 2, h // 2), w, h)
                lam = h264_lambda(float(np.mean([p.qp for p in p_full])))
                opts = {  # name: (planes, stream bytes, side bytes)
                    "filter": (f_out, len(s_full), f_side), "up": (u_out, len(s_half), u_side),
                    "plain": (list(dec_full), len(s_full), 0), "bicubic": (list(bic), len(s_half), 0)}
                cost = {k: weighted_sse(src, o[0]) + lam * (o[1] + o[2]) * 8 for k, o in opts.items()}
                pick = {"M1": "up" if cost["up"] < cost["filter"] else "filter", "M0": "filter",
                        "A1": "plain", "A2": "bicubic" if cost["bicubic"] < cost["plain"] else "plain"}
                for k, name in pick.items():
                    planes, nbytes, side = opts[name]
                    curves[k]["bytes"] += nbytes
                    curves[k]["side"] += side
                    outs[k].append(planes)
                seg_info.append({"frames": [a, b], "lambda": lam, "M1": pick["M1"], "A2": pick["A2"],
                                 "cost": cost})
            point = {"value": value, "segments": seg_info}
            for k in curves:
                planes = [np.concatenate([o[i] for o in outs[k]]) for i in range(3)]
                n = planes[0].shape[0]
                flat = np.concatenate([p.reshape(n, -1) for p in planes], 1).ravel()
                bits = (curves[k]["bytes"] + curves[k]["side"]) * 8
                point[k] = {"bytes": curves[k]["bytes"], "side_bytes": curves[k]["side"],
                            "bpp": bits / (w * h * v.frames), **fair.score_yuv(raw, flat, w, h)}
                point[k].pop("per_frame_y", None)
            results["points"].setdefault(v.name, []).append(point)
            results["points"][v.name].sort(key=lambda p: p["value"])
            write_json(path, results)
            print(f"[h7 {args.set}/{args.base}] {v.name} {value}: M1 {point['M1']['psnr_yuv']:.3f} dB "
                  f"{point['M1']['bpp']:.4f} bpp ({[s['M1'] for s in seg_info]})  M0 "
                  f"{point['M0']['psnr_yuv']:.3f}  A2 picks {[s['A2'] for s in seg_info]}  "
                  f"{time.time() - started:.0f} s", flush=True)
    return 0


def h7_bd(set_name: str, base: str, test: str, anchor: str) -> dict[str, float]:
    data = read_json(h7_path(set_name, base))
    if data is None:
        raise SystemExit(f"no H7 run for {set_name}/{base}")
    out = {}
    for name, points in data["points"].items():
        if len(points) != len(POINTS):
            raise SystemExit(f"H7 {set_name}/{base}/{name}: {len(points)} of {len(POINTS)} points")
        t = fair.curve_of([p[test] for p in points])
        out[name] = fair.compare(fair.curve_of([p[anchor] for p in points]), t,
                                 band=fair.streaming_band(t))["bd_rate"]
    return out


def cmd_verdict_h7(args) -> int:
    lines, failed = [], []
    m1, m0 = h7_bd("camera1080", "x264_lowdelay", "M1", "A1"), h7_bd("camera1080", "x264_lowdelay", "M0", "A1")
    gain = mean(m0.values()) - mean(m1.values())
    worse = [n for n in m1 if m1[n] > m0[n]]
    ok1 = gain >= 2.0 and not worse
    lines.append(f"  1. vs A1: mode {mean(m1.values()):+.2f}%, filter alone {mean(m0.values()):+.2f}% "
                 f"({gain:+.2f} points, bar +2.0; videos worse: {worse or 'none'})  {'PASS' if ok1 else 'FAIL'}")
    vs_a2 = h7_bd("camera1080", "x264_lowdelay", "M1", "A2")
    ok2 = mean(vs_a2.values()) <= -5.0 and max(vs_a2.values()) <= 0.0
    lines.append(f"  2. vs A2 (plain switching): mean {mean(vs_a2.values()):+.2f}%, worst "
                 f"{max(vs_a2.values()):+.2f}% (bar -5%, every video <= 0%)  {'PASS' if ok2 else 'FAIL'}")
    ok3 = True
    for s in ("screen", "anim"):
        a, b = mean(h7_bd(s, "x264_lowdelay", "M1", "A1").values()), mean(h7_bd(s, "x264_lowdelay", "M0", "A1").values())
        ok = a <= b
        ok3 = ok3 and ok
        lines.append(f"  3. {s}: mode {a:+.2f}%, filter alone {b:+.2f}%  {'PASS' if ok else 'FAIL'}")
    for n, ok in (("worth adding", ok1), ("better than plain switching", ok2), ("no harm elsewhere", ok3)):
        if not ok:
            failed.append(n)
    for s, base in (("camera1080", "nvenc_lowlatency"), ("camera720", "x264_lowdelay")):
        if h7_path(s, base).is_file():
            r = mean(h7_bd(s, base, "M1", "A1").values())
            r0 = mean(h7_bd(s, base, "M0", "A1").values())
            r2 = mean(h7_bd(s, base, "M1", "A2").values())
            lines.append(f"  reported {s}/{base}: mode {r:+.2f}%, filter alone {r0:+.2f}% vs A1; "
                         f"mode {r2:+.2f}% vs A2")
    text = f"GATE H7: {'PASSED' if not failed else 'FAILED (' + ', '.join(failed) + ')'}\n" + "\n".join(lines)
    print(text)
    write_json(OUT / "h7_verdict.json", {"failed": failed, "passed": not failed, "lines": lines})
    (OUT / "h7_verdict.txt").write_text(text + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("devsets")
    p.add_argument("--set", nargs="*", choices=list(RUNGS), help="only these")
    p.set_defaults(func=cmd_devsets)
    p = sub.add_parser("anchors")
    p.add_argument("--set", choices=list(SETS), required=True)
    p.add_argument("--bases", default=",".join(BASES))
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(func=cmd_anchors)
    p = sub.add_parser("fit-map")
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--base", choices=list(BASES), required=True)
    p.add_argument("--limit", type=int, default=0, help="smoke tests only")
    p.add_argument("--out", type=Path, help="smoke tests only")
    p.set_defaults(func=cmd_fit_map)
    p = sub.add_parser("score")
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--base", choices=list(BASES), required=True)
    p.add_argument("--set", choices=list(SETS), required=True)
    p.add_argument("--full", action="store_true", help="also run the 15-level search")
    p.add_argument("--limit", type=int, default=0, help="smoke tests only")
    p.add_argument("--map", type=Path, help="smoke tests only")
    p.add_argument("--out", type=Path, help="smoke tests only")
    p.set_defaults(func=cmd_score)
    sub.add_parser("verdict-h4").set_defaults(func=cmd_verdict_h4)
    sub.add_parser("verdict-h5").set_defaults(func=cmd_verdict_h5)
    sub.add_parser("lsq-gate").set_defaults(func=cmd_lsq_gate)
    sub.add_parser("compare-lsq").set_defaults(func=cmd_compare_lsq)
    sub.add_parser("fix-check").set_defaults(func=cmd_fix_check)
    sub.add_parser("compare-fix").set_defaults(func=cmd_compare_fix)
    sub.add_parser("h5-main").set_defaults(func=cmd_h5_main)
    p = sub.add_parser("compare-pilot")
    p.add_argument("--check", action="store_true", help="only the camera x264 low-delay sanity check")
    p.set_defaults(func=cmd_compare_pilot)
    p = sub.add_parser("h7")
    p.add_argument("--set", choices=list(H7_SETS), required=True)
    p.add_argument("--base", choices=list(BASES), required=True)
    p.set_defaults(func=cmd_h7)
    sub.add_parser("verdict-h7").set_defaults(func=cmd_verdict_h7)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
