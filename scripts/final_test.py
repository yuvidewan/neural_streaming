"""The final test (docs/PLAN_hybrid.md, amendment 1c part 2): one run over videos nobody has looked at.

    python scripts/final_test.py jobs    --suite final     # what there is to do, and about how long it takes
    python scripts/final_test.py lock                      # amendment 2: fingerprints of everything the run uses
    python scripts/final_test.py run     --suite final     # goes on after a stop; the log has no quality numbers
    python scripts/final_test.py report  --suite final     # only when every job is finished
    python scripts/final_test.py streams --suite final     # after the run: one stream per group for the two players

The other suites are for trying it: `dev` (the development videos; `repeat` compares with gate S4's stored scores)
and `trial` (generated clips with the odd sizes and frame rates of the test set; `make-trial` writes them).

One job is one encoder setting on one clip; its points are saved one by one in outputs/p22_final_test/runs/<suite>.
Kinds of jobs:
  filter     an H.264 stream without and with our filter (the scorer that gate S4 used); on x264 low-delay also with the
             rebuilt network of Hu et al. at full size (B2); with x264's visual tuning also VMAF NEG, VMAF, MS-SSIM
  reference  x265, no filter
  sizes      the clip coded at 2/3, 1/2 and 1/4 size and enlarged again: plain (B1), rebuilt network (B2, 1/2
             only), our filters (B3); quality is always measured at full size
  cbr        NVENC at a constant bitrate
x264 and x265 always run with 4 threads, because their streams depend on the number of threads.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_live as hl  # noqa: E402
import hybrid_savings as hs  # noqa: E402
from hybrid import load_tables  # noqa: E402
from nvc.hybrid import sei  # noqa: E402
from nvc.hybrid.filter import bilinear2x_int, to_uint8  # noqa: E402
from nvc.hybrid.rebuilt import RebuiltPostProcessor  # noqa: E402
from nvc.hybrid.splitfilter import SplitFilter  # noqa: E402

e, fair = hs.e, hs.fair
ROOT = e.REPO
OUT = ROOT / "outputs" / "p22_final_test"
CLIPS, TRIAL = Path("C:/hybrid_scratch/final_test"), Path("C:/hybrid_scratch/final_trial")
GENERATED, GENERATED_LIST = Path("C:/fair_scratch/screen_test"), ROOT / "outputs" / "p19_hybrid_phase2" / "screen_test_manifest.json"
REBUILT = {"full": Path("C:/hybrid_scratch/rebuilt_full/best.pt"), "half": Path("C:/hybrid_scratch/rebuilt_half/best.pt")}
WORK = CLIPS / "_work"                   # one uncompressed original at a time, for the viewer scores
LOCK = ROOT / "configs" / "final_test.json"
S4_SCORES = ROOT / "outputs" / "p21_more_savings" / "step3" / "scores"

WIDE, NARROW = tuple(range(8, 47, 2)), tuple(range(20, 45, 2))
LOWEST, HIGHEST = 2, 51                 # x264 at CRF 0 is a lossless format that browsers do not play
HEADLINE = ("x264_lowdelay", "x264_default")
VISUAL = "x264_default_visual"
REPORTED = ("x264_veryfast_lowdelay", "nvenc_lowlatency", "qsv_lowdelay")
REFERENCES = ("x265_lowdelay", "x265_default")
SIZES = ("2/3", "1/2", "1/4")
RUNGS = {(1280, 720): (1.5, 4.0), (854, 480): (0.8, 1.5), (640, 360): (0.4, 0.8)}      # Mbit/s at 30 frames/s (R3)
CBR_KBITS = (3000, 4500, 6000, 8000)                                                  # at 30 frames/s
CONTENT = {"uvg": "camera", "mcljcv": "camera", "xiph": "camera", "films": "animation", "screen": "screen", "generated": "screen", "games": "screen"}
CUTS = (("Beauty", "Bosphorus"), ("HoneyBee", "Jockey"), ("ReadySetGo", "YachtRide"))
LONG = ("Bosphorus", "Jockey")
THREADS = ("-threads", "4")


# --------------------------------------------------------------------------------------------
# clips
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Clip:
    group: str
    name: str
    content: str                                    # camera, screen or animation: which filter
    width: int
    height: int
    rate: str                                       # frames per second, exact: "30", "30000/1001"
    frames: int
    parts: tuple[tuple[Path, int], ...]             # (file, how many of its first frames), one after the other

    @property
    def fps(self) -> float:
        return float(Fraction(self.rate))

    def video(self, size: tuple[int, int] | None = None) -> "fair.YuvVideo":
        w, h = size or (self.width, self.height)
        return fair.YuvVideo(f"{self.group}/{self.name}", self.parts[0][0], w, h, self.fps, self.frames)

    def read(self) -> np.ndarray:
        """All frames as flat 4:2:0 bytes."""
        one = self.width * self.height * 3 // 2
        out, at = np.empty(self.frames * one, np.uint8), 0
        for path, count in self.parts:
            read = read_y4m if path.suffix == ".y4m" else read_raw
            read(path, self, out[at:at + count * one].reshape(count, one))
            at += count * one
        if at != out.size:
            raise ValueError(f"{self.name}: the parts have {at // one} frames, not {self.frames}")
        return out


def read_raw(path: Path, _clip: Clip, rows: np.ndarray) -> None:
    with path.open("rb") as f:
        if f.readinto(memoryview(rows).cast("B")) != rows.size:
            raise ValueError(f"{path} is too short")


def read_y4m(path: Path, clip: Clip, rows: np.ndarray) -> None:
    with path.open("rb") as f:
        head = f.readline(300).split()
        tags = {t[:1]: t[1:].decode() for t in head[1:]}
        rate = Fraction(tags[b"F"].replace(":", "/"))
        if head[0] != b"YUV4MPEG2" or (int(tags[b"W"]), int(tags[b"H"])) != (clip.width, clip.height) or rate != Fraction(clip.rate) \
                or tags.get(b"C", "420") not in ("420", "420jpeg", "420mpeg2", "420paldv"):
            raise ValueError(f"{path}: unexpected header {head}")
        for i, row in enumerate(rows):
            if not f.readline(100).startswith(b"FRAME") or f.readinto(memoryview(row)) != row.size:
                raise ValueError(f"{path}: frame {i} is not whole")


def final_clips() -> dict[str, list[Clip]]:
    originals = e.read_json(OUT / "originals.json")["clips"]
    out: dict[str, list[Clip]] = {g: [] for g in CONTENT}
    files = {}
    for key, c in originals.items():
        group, name = key.split("/")
        files[name] = CLIPS / group / c["file"]
        rate = str(Fraction(c["rate"].replace(":", "/")))
        out[group].append(Clip(group, name, CONTENT[group], c["width"], c["height"], rate, 96, ((files[name], 96),)))
    for name, c in e.read_json(OUT / "clips.json")["clips"].items():
        out[c["group"]].append(Clip(c["group"], name, "screen", c["width"], c["height"], str(c["fps"]), c["frames"],
                                    ((CLIPS / c["group"] / c["file"], c["frames"]),)))
    out["generated"] = manifest_clips(GENERATED_LIST, "generated", "screen", GENERATED)
    uvg = {c.name: c for c in out["uvg"]}
    out["cuts"] = [Clip("cuts", f"{a}_{b}", "camera", 1920, 1080, uvg[a].rate, 96, ((files[a], 48), (files[b], 48))) for a, b in CUTS]
    out["long"] = [Clip("long", n, "camera", 1920, 1080, uvg[n].rate, 300, ((files[n], 300),)) for n in LONG]
    return {g: sorted(cs, key=lambda c: c.name) for g, cs in out.items()}


def manifest_clips(path: Path, group: str, content: str, files: Path | None = None) -> list[Clip]:
    videos = [fair.YuvVideo.from_json(x, files or path.parent) for x in e.read_json(path)["videos"]]
    return [Clip(group, v.name, content, v.width, v.height, f"{v.fps:g}", v.frames, ((v.path, v.frames),)) for v in videos]


def dev_clips() -> dict[str, list[Clip]]:
    return {s: manifest_clips(e.SETS[s], s, c) for s, c in (("camera1080", "camera"), ("screen", "screen"), ("anim", "animation"))}


# name: (content, width, height, frame rate, frames); what is odd in the test set, on pictures made by a program
TRIAL_CLIPS = {"phone": ("screen", 1078, 2220, "15", 40), "ntsc": ("camera", 1920, 1080, "30000/1001", 40), "film": ("animation", 1920, 1080, "24000/1001", 40)}


def trial_clips(folder: Path = TRIAL) -> dict[str, list[Clip]]:
    out = {"trial": [Clip("trial", n, c, w, h, r, k, ((folder / f"{n}.y4m", k),)) for n, (c, w, h, r, k) in TRIAL_CLIPS.items()]}
    ntsc = out["trial"][1]
    out["cuts"] = [Clip("cuts", "ntsc_ntsc", "camera", ntsc.width, ntsc.height, ntsc.rate, 40, ((ntsc.parts[0][0], 20), (ntsc.parts[0][0], 20)))]
    return out


def draw(w: int, h: int, frames: int, seed: int) -> Iterator[bytes]:
    """Moving ramps with noise, and sharp boxes that jump: flat 4:2:0 frames."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    grain = rng.normal(0, 4, (h, w))
    boxes = rng.integers(0, [h, w, 200], (40, 3))
    for t in range(frames):
        y = 120 + 60 * np.sin((xx + 5 * t) / 37) + 35 * np.cos((yy - 3 * t) / 23) + np.roll(grain, 7 * t, 1)
        for by, bx, tone in boxes:
            top, left = int(by), int((bx + 8 * (t // 5)) % w)
            y[top:top + 18, left:left + 30] = 16 + tone
        cy, cx = yy[::2, ::2], xx[::2, ::2]
        u, v = 128 + 30 * np.sin((cx + cy + 4 * t) / 61), 128 + 30 * np.cos((cx - 2 * t) / 47)
        yield b"".join(np.clip(np.round(p), 16, 235).astype(np.uint8).tobytes() for p in (y, u, v))


def write_y4m(clip: Clip, seed: int) -> None:
    path = clip.parts[0][0]
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = Fraction(clip.rate)
    with path.open("wb") as f:
        f.write(f"YUV4MPEG2 W{clip.width} H{clip.height} F{rate.numerator}:{rate.denominator} Ip A1:1 C420jpeg\n".encode())
        for frame in draw(clip.width, clip.height, clip.frames, seed):
            f.write(b"FRAME\n" + frame)


# --------------------------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    kind: str                                       # filter, reference, sizes, cbr
    base: str                                       # an arm of nvc.evaluation.fair
    clip: Clip
    values: tuple[int, ...]
    size: tuple[int, int] | None = None             # a smaller size of the streaming ladder
    band: tuple[float, float] | None = None         # bits per pixel that the points must reach on both ends
    rebuilt: bool = False                           # also the rebuilt network at full size

    @property
    def id(self) -> str:
        small = f"_{self.size[1]}p" if self.size else ""
        return f"{self.kind}{small}/{self.base}/{self.clip.group}_{self.clip.name}"

    @property
    def wanted(self) -> list:
        return [(s, x) for s in SIZES for x in self.values] if self.kind == "sizes" else list(self.values)

    def seconds(self) -> float:
        """A rough guess, for the time left: seconds per point of 96 frames at 1080p were measured on 2026-12-29."""
        w, h = self.size or (self.clip.width, self.clip.height)
        per = {"filter": 16.0 if self.base == VISUAL else 12.6, "reference": 3.0, "sizes": 5.5, "cbr": 12.6}[self.kind] + (0.6 if self.rebuilt else 0.0)
        return per * len(self.wanted) * w * h / (1920 * 1080) * self.clip.frames / 96


def rung_band(size: tuple[int, int]) -> tuple[float, float]:
    low, high = RUNGS[size]
    return low * 1e6 / 30 / (size[0] * size[1]), high * 1e6 / 30 / (size[0] * size[1])


def jobs(suite: str) -> list[Job]:
    clips = {"final": final_clips, "dev": dev_clips, "trial": trial_clips}[suite]()
    main = [c for g, cs in clips.items() if g not in ("cuts", "long") for c in cs]
    ladder = [*clips["uvg"], *(c for c in clips["mcljcv"] if int(c.name[-2:]) <= 10)] if suite == "final" else [c for c in main if c.content == "camera"]
    band = fair.STREAMING_BAND_BPP
    out = [Job("filter", b, c, WIDE, band=band, rebuilt=b == "x264_lowdelay") for b in HEADLINE for c in main]
    out += [Job("sizes", "x264_lowdelay", c, WIDE) for c in main]
    out += [Job("filter", VISUAL, c, NARROW, band=band) for c in main]
    out += [Job("reference", b, c, WIDE, band=band) for b in REFERENCES for c in main]
    out += [Job("filter", b, c, NARROW, size, rung_band(size)) for size in RUNGS for b in HEADLINE for c in ladder]
    out += [Job("filter", b, c, NARROW, band=band) for g in ("cuts", "long") for b in HEADLINE for c in clips.get(g, [])]
    out += [Job("cbr", "nvenc_cbr", c, CBR_KBITS) for c in main]
    out += [Job("filter", b, c, NARROW, band=band) for b in REPORTED for c in main]
    return out


def key_of(point: dict):
    return (point["size"], point["value"]) if "size" in point else point["value"]


def pending(job: Job, points: list[dict]) -> list:
    """The points still to do. When the planned ones are there and the curve does not reach both ends of the band, one
    more at that end, in steps of 2 (amendment 1c part 2, "Too narrow a range")."""
    have = {key_of(p) for p in points}
    todo = [x for x in job.wanted if x not in have]
    if todo or job.band is None:
        return todo
    if max(p["plain"]["bpp"] for p in points) < job.band[1] and min(have) - 2 >= LOWEST:
        todo.append(min(have) - 2)
    if min((p.get("ours") or p["plain"])["bpp"] for p in points) > job.band[0] and max(have) + 2 <= HIGHEST:
        todo.append(max(have) + 2)
    return todo


# --------------------------------------------------------------------------------------------
# pictures
# --------------------------------------------------------------------------------------------


def encode(raw: np.ndarray, v, rate: str, arm, value: int) -> bytes:
    threads = THREADS if arm.encoder in ("libx264", "libx265") else ()
    return fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{v.width}x{v.height}", "-r", rate, "-i", "-", "-frames:v", str(v.frames),
                       *arm.arguments(value), *threads, "-pix_fmt", "yuv420p", "-f", arm.muxer, "-"], memoryview(raw))


def decode(stream: bytes, muxer: str, v) -> np.ndarray:
    out = np.frombuffer(fair._pipe(["-f", muxer, "-i", "-", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stream), np.uint8)
    if out.size != v.frames * v.frame_bytes:
        raise RuntimeError(f"{v.name}: {out.size} bytes came back for {v.frames} frames of {v.width}x{v.height}")
    return out


def scaled(raw: np.ndarray, size: tuple[int, int], new: tuple[int, int]) -> np.ndarray:
    """Lanczos, the plan's one scaling rule."""
    out = fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{size[0]}x{size[1]}", "-i", "-", "-vf", f"scale={new[0]}:{new[1]}:flags={e.LADDER}",
                      "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], memoryview(raw).cast("B"))
    return np.frombuffer(out, np.uint8)


def fitted(raw: np.ndarray, size: tuple[int, int], new: tuple[int, int]) -> np.ndarray:
    """Cut at the right and the bottom, or go on with the last column and row, to the new size."""
    if size == new:
        return raw
    (w, h), (nw, nh) = size, new
    planes = []
    for p, d in zip(fair.split_planes(raw, w, h), (1, 2, 2)):
        p = p[:, :nh // d, :nw // d]
        planes.append(np.pad(p, ((0, 0), (0, nh // d - p.shape[1]), (0, nw // d - p.shape[2])), mode="edge").reshape(len(p), -1))
    return np.concatenate(planes, 1).ravel()


def whole_half(size: tuple[int, int]) -> tuple[int, int]:
    """The size whose half is even: a multiple of 4 (only 1078x2220 changes, to 1080x2220)."""
    return -(-size[0] // 4) * 4, -(-size[1] // 4) * 4


def small_size(size: tuple[int, int], name: str) -> tuple[int, int]:
    """Sides rounded to even; 1/2 is the half of `whole_half`."""
    if name == "1/2":
        return whole_half(size)[0] // 2, whole_half(size)[1] // 2
    return tuple(2 * round(x * Fraction(name) / 2) for x in size)


def shrink(raw: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    full = whole_half(size) if name == "1/2" else size
    return scaled(fitted(raw, size, full), full, small_size(size, name))


def enlarge(raw: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    full = whole_half(size) if name == "1/2" else size
    return fitted(scaled(raw, small_size(size, name), full), full, size)


def quality(rows: np.ndarray, bpp: float) -> dict:
    y, u, v = (float(x) for x in rows.mean(0))
    return {"bpp": bpp, "psnr_y": y, "psnr_u": u, "psnr_v": v, "psnr_yuv": fair.psnr_yuv(y, u, v)}


def psnr(src, planes_of: Callable[[int], Iterable[torch.Tensor]], frames: int, dev) -> np.ndarray:
    """[frames, 3] PSNR per plane; `planes_of(f)` gives frame f's three planes [1, 1, ., .]."""
    return np.concatenate([hs.psnr_rows([p.float() for p in planes_of(f)], [s.float() for s in e.plane_tensors(src, f, dev)]).cpu().numpy() for f in range(frames)])


def psnr_of(src, flat: np.ndarray, v, dev) -> np.ndarray:
    planes = fair.split_planes(flat, v.width, v.height)
    return psnr(src, lambda f: e.plane_tensors(planes, f, dev), v.frames, dev)


def viewer_scores(reference: Path, flat: np.ndarray, v) -> dict:
    """VMAF NEG, VMAF and luma MS-SSIM (also in dB) of flat frames against a raw 4:2:0 file, means over the frames."""
    raw = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{v.width}x{v.height}", "-r", "30"]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *raw, "-i", "-", *raw, "-i", str(reference.resolve()), "-lavfi",
                        r"[0:v][1:v]libvmaf=model=version=vmaf_v0.6.1neg\\:name=neg|version=vmaf_v0.6.1\\:name=vmaf:feature=name=float_ms_ssim:"
                        "log_fmt=json:log_path=scores.json:n_threads=8", "-f", "null", "-"], input=memoryview(flat).cast("B"), capture_output=True, check=True, cwd=tmp)
        log = json.loads((Path(tmp) / "scores.json").read_text())
    if len(log["frames"]) != v.frames:
        raise RuntimeError(f"{v.name}: {len(log['frames'])} frames were compared, not {v.frames}")
    neg, vmaf, ssim = (float(log["pooled_metrics"][k]["mean"]) for k in ("neg", "vmaf", "float_ms_ssim"))
    return {"vmaf_neg": neg, "vmaf": vmaf, "ms_ssim": ssim, "ms_ssim_db": -10 * math.log10(max(1 - ssim, 1e-10))}


class Tools:
    """The filters and the rebuilt networks on one device, loaded when they are first needed."""

    def __init__(self, device: str, rebuilt: dict[str, Path] = REBUILT) -> None:
        self.dev, self.paths, self.filters, self.networks = torch.device(device), rebuilt, {}, {}

    def filter(self, clip: Clip, height: int):
        name = hl.shipped_model(clip.content, height)
        if name not in self.filters:
            self.filters[name] = (SplitFilter(load_tables(e.models_dir(name) / "int_tables.npz"), self.dev), np.array(e.read_json(hs.units_path(name))["units"]))
        return name, *self.filters[name]

    def network(self, size: str) -> RebuiltPostProcessor:
        if size not in self.networks:
            model = RebuiltPostProcessor()
            model.load_state_dict(torch.load(self.paths[size], map_location="cpu", weights_only=True)["model"])
            self.networks[size] = model.to(self.dev).eval()
        return self.networks[size]

    def score(self, clip: Clip, base: str, v, src, pt, measure=None) -> dict:
        name, sf, units = self.filter(clip, v.height)
        table = hs.map_for(name, hl.MAP_BASE.get(base, base))
        return hs.score_point(sf, e.MODELS[name], table, units, v, src, pt, False, measure=measure, only_corrected=True)

    @torch.no_grad()
    def rebuilt(self, size: str, src, dec, v) -> np.ndarray:
        """PSNR of the rebuilt network's pictures; at "half" `dec` is half of `whole_half` and is enlarged bilinearly first."""
        net = self.network(size)

        def picture(f: int):
            planes = e.plane_tensors(dec, f, self.dev)
            if size == "half":
                planes = [bilinear2x_int(p) for p in planes]
            out = net(*(p.float().div(255.0) for p in planes))
            return [to_uint8(p)[..., :v.height // d, :v.width // d] for p, d in zip(out, (1, 2, 2))]
        return psnr(src, picture, v.frames, self.dev)


def ahead(make: Callable, items: list) -> Iterator:
    """make(x) for every item, always one item ahead in a second thread: the encoder works while the GPU scores."""
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(make, items[0]) if items else None
        for i in range(len(items)):
            done = waiting.result()
            waiting = pool.submit(make, items[i + 1]) if i + 1 < len(items) else None
            yield done


# --------------------------------------------------------------------------------------------
# the four kinds of jobs: each yields finished points
# --------------------------------------------------------------------------------------------


def sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def filter_point(job: Job, tools: Tools, v, src, pt, reference: Path | None) -> dict:
    scores = (lambda flat: viewer_scores(reference, flat, v)) if reference else None
    r = tools.score(job.clip, job.base, v, src, pt, scores)
    point = {"value": pt.value, "bytes": len(pt.stream), "stream_sha256": sha(pt.stream), "decoded_sha256": sha(pt.flat), "frame_bytes": [pt.sizes[p.decode_index] for p in pt.pics],
             "plain": r["off"] | (scores(pt.flat) if scores else {}), "ours": r["corrected"], "corrections": [[f, len(data)] for f, data in r["sent"]]}
    if job.rebuilt:
        point["rebuilt"] = quality(tools.rebuilt("full", src, pt.dec, v), point["plain"]["bpp"])
    return point


def do_filter(job: Job, tools: Tools, points: list[dict]) -> Iterator[dict]:
    clip, v = job.clip, job.clip.video(job.size)
    raw = clip.read()
    if job.size:
        raw = scaled(raw, (clip.width, clip.height), job.size)
    src, arm = fair.split_planes(raw, v.width, v.height), fair.ARMS[job.base]

    def coded(value: int):
        rate = round(value * clip.fps / 30) if job.kind == "cbr" else value
        stream = encode(raw, v, clip.rate, arm, rate)
        decoded = decode(stream, arm.muxer, v)
        pt = hs.Coded(value, stream, decoded, v)
        pt.flat = decoded
        return pt
    reference = None
    if job.base == VISUAL:
        WORK.mkdir(parents=True, exist_ok=True)
        reference = WORK / "original.yuv"
        raw.tofile(reference)
    while todo := pending(job, points):
        for pt in ahead(coded, todo):
            point = filter_point(job, tools, v, src, pt, reference)
            if job.kind == "cbr":
                point |= {"target_kbits": round(pt.value * clip.fps / 30), "seconds_of_video": v.frames / clip.fps}
            yield point
    if reference:
        reference.unlink()


def do_reference(job: Job, tools: Tools, points: list[dict]) -> Iterator[dict]:
    clip, v, raw, arm = job.clip, job.clip.video(), job.clip.read(), fair.ARMS[job.base]
    src = fair.split_planes(raw, v.width, v.height)

    def coded(value: int):
        stream = encode(raw, v, clip.rate, arm, value)
        return value, stream, decode(stream, arm.muxer, v)
    while todo := pending(job, points):
        for value, stream, decoded in ahead(coded, todo):
            yield {"value": value, "bytes": len(stream), "stream_sha256": sha(stream), "decoded_sha256": sha(decoded),
                   "plain": quality(psnr_of(src, decoded, v, tools.dev), len(stream) * 8 / v.luma_pixels)}


def do_sizes(job: Job, tools: Tools, points: list[dict]) -> Iterator[dict]:
    clip, v, raw, arm = job.clip, job.clip.video(), job.clip.read(), fair.ARMS[job.base]
    full, src = (v.width, v.height), fair.split_planes(raw, v.width, v.height)
    todo = pending(job, points)
    for name in SIZES:
        values = [x for s, x in todo if s == name]
        if not values:
            continue
        small, sv = shrink(raw, full, name), clip.video(small_size(full, name))
        small_src = fair.split_planes(small, sv.width, sv.height)

        def coded(value: int):
            stream = encode(small, sv, clip.rate, arm, value)
            decoded = decode(stream, arm.muxer, sv)
            return hs.Coded(value, stream, decoded, sv), enlarge(decoded, full, name)
        for pt, plain in ahead(coded, values):
            r = tools.score(clip, job.base, sv, small_src, pt, lambda flat: {"full": psnr_of(src, enlarge(flat, full, name), v, tools.dev)})["corrected"]
            bpp = len(pt.stream) * 8 / v.luma_pixels
            point = {"size": name, "value": pt.value, "bytes": len(pt.stream), "stream_sha256": sha(pt.stream), "coded_size": [sv.width, sv.height],
                     "plain": quality(psnr_of(src, plain, v, tools.dev), bpp),
                     "ours": quality(r["full"], (len(pt.stream) + r["side_bytes"]) * 8 / v.luma_pixels) | {"side_bytes": r["side_bytes"], "psnr_yuv_small": r["psnr_yuv"]}}
            if name == "1/2":
                point["rebuilt"] = quality(tools.rebuilt("half", src, pt.dec, v), bpp)
            yield point


DO = {"filter": do_filter, "cbr": do_filter, "reference": do_reference, "sizes": do_sizes}


# --------------------------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------------------------


def folder(suite: str) -> Path:
    return OUT / "runs" / suite


def job_path(suite: str, job: Job) -> Path:
    return folder(suite) / f"{job.id}.json.gz"


def load(suite: str, job: Job) -> dict:
    return e.read_json(job_path(suite, job), {"job": job.id, "clip": [job.clip.group, job.clip.name], "frames": job.clip.frames, "fps": job.clip.fps,
                                              "size": list(job.size or (job.clip.width, job.clip.height)), "band": job.band, "seconds": 0.0, "points": []})


def finished(suite: str, job: Job) -> bool:
    return not pending(job, load(suite, job)["points"])


def run_job(suite: str, job: Job, tools: Tools) -> dict:
    data, began = load(suite, job), time.time()
    for point in DO[job.kind](job, tools, data["points"]):
        data["points"].append(point)
        data["points"].sort(key=lambda p: (p.get("size", ""), p["value"]))
        data["seconds"], began = data["seconds"] + time.time() - began, time.time()
        e.write_json(job_path(suite, job), data)
    if pending(job, data["points"]):
        raise RuntimeError(f"{job.id}: points are missing")
    return data


def say(*text) -> None:
    print(time.strftime("[%m-%d %H:%M]"), *text, flush=True)


def selected(args) -> list[Job]:
    todo = [j for j in jobs(args.suite) if not args.only or re.search(args.only, j.id)]
    if args.values:
        values = tuple(int(x) for x in args.values.split(","))
        todo = [Job(j.kind, j.base, j.clip, tuple(x for x in j.values if x in values), j.size, None, j.rebuilt) for j in todo]
    return [j for j in todo if j.values]


def cmd_jobs(args) -> int:
    todo, kinds = selected(args), {}
    for j in todo:
        k = kinds.setdefault(f"{j.id.split('/')[0]} {j.base}", [0, 0, 0.0])
        k[0], k[1], k[2] = k[0] + 1, k[1] + len(j.wanted), k[2] + j.seconds() / 3600
    for name, (n, points, hours) in kinds.items():
        print(f"{name:40} {n:4} jobs {points:6} points  about {hours:5.1f} h")
    done = sum(finished(args.suite, j) for j in todo)
    print(f"{len(todo)} jobs, {sum(len(j.wanted) for j in todo)} points, about {sum(j.seconds() for j in todo) / 3600:.0f} h in all; {done} jobs are finished")
    return 0


def cmd_run(args) -> int:
    if args.suite == "final" and (args.only or args.values or args.device != "cuda"):
        raise SystemExit("the final run has no options")
    if args.suite == "final" and (problems := check_lock()):
        raise SystemExit("the final run needs exactly what amendment 2 locked:\n  " + "\n  ".join(problems))
    try:                                                       # the laptop must not fall asleep while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except AttributeError:
        pass
    everything = selected(args)
    todo = [j for j in everything if not finished(args.suite, j)]
    tools, work, failed, spent, guessed = Tools(args.device), sum(j.seconds() for j in everything), [], 0.0, 0.0
    left = sum(j.seconds() for j in todo)
    say(f"{len(everything) - len(todo)} of {len(everything)} jobs were finished before")
    for j in todo:
        began, missing = time.time(), len(pending(j, load(args.suite, j)["points"]))
        try:
            run_job(args.suite, j, tools)
        except Exception as problem:  # noqa: BLE001  one bad job must not cost the night; the run then ends as not complete
            failed.append(j.id)
            say(f"FAILED {j.id}: {type(problem).__name__}: {problem}")
            if len(failed) >= args.give_up:
                say("STOPPED: too many jobs fail")
                return 1
            continue
        left -= j.seconds()
        spent, guessed = spent + time.time() - began, guessed + j.seconds() * max(missing, 1) / len(j.wanted)
        say(f"{100 * (1 - left / work):5.1f}% done, about {left / guessed * spent / 3600:.1f} h left | {j.id} in {(time.time() - began) / 60:.1f} min")
    say("NOT COMPLETE, failed: " + ", ".join(failed) if failed else "ALL JOBS DONE")
    return 1 if failed else 0


# --------------------------------------------------------------------------------------------
# amendment 2: what the one run uses
# --------------------------------------------------------------------------------------------

CODE = ("scripts/final_test.py", "scripts/final_report.py", "scripts/hybrid_savings.py", "scripts/hybrid_v2_eval.py", "scripts/hybrid_live.py", "scripts/hybrid.py",
        "src/nvc/evaluation/fair.py", *(f"src/nvc/hybrid/{n}.py" for n in ("sender", "correction", "splitfilter", "intfilter", "fastint", "filter", "h264", "sei", "rebuilt")),
        "configs/hybrid_frozen.json", "outputs/p22_final_test/originals.json", "outputs/p22_final_test/clips.json", "outputs/p19_hybrid_phase2/screen_test_manifest.json")


def file_sha(path: Path, text: bool = False) -> str:
    """SHA-256; text files with Unix line ends, so that every checkout gives the same."""
    if text:
        return sha(path.read_bytes().replace(b"\r\n", b"\n"))
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprints() -> dict:
    frozen = e.read_json(ROOT / "configs" / "hybrid_frozen.json")
    driver = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip()
    return {"code": {n: file_sha(ROOT / n, True) for n in CODE},
            "frozen": {n: file_sha(ROOT / n, not n.endswith(".bin")) for n in frozen["sha256"]},
            "weights": {str(p).replace("\\", "/"): file_sha(p) for p in (*(e.models_dir(n) / "int_tables.npz" for n in frozen["filters"].values()), *REBUILT.values())},
            "programs": {"ffmpeg": fair.ffmpeg_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "graphics": driver, "numpy": np.__version__},
            "jobs": sha("\n".join(f"{j.id} {j.wanted} {j.band}" for j in jobs("final")).encode())}


def clip_files() -> dict[str, tuple[Path, str]]:
    """Every file of the test: (where it is, its SHA-256 from the download or the generator)."""
    out = {k: (CLIPS / k.split("/")[0] / c["file"], c["sha256"]) for k, c in e.read_json(OUT / "originals.json")["clips"].items()}
    out |= {f"{c['group']}/{n}": (CLIPS / c["group"] / c["file"], c["sha256"]) for n, c in e.read_json(OUT / "clips.json")["clips"].items()}
    return out | {f"generated/{v['name']}": (GENERATED / v["path"], v["sha256"]) for v in e.read_json(GENERATED_LIST)["videos"]}


def wrong_clips() -> list[str]:
    files = clip_files()
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda x: file_sha(x[0]) if x[0].is_file() else "missing", files.values()))
    return [k for (k, (_, want)), have in zip(files.items(), got) if have != want]


def differences(locked: dict, now: dict) -> list[str]:
    return [f"{part}: {n}" for part in locked if isinstance(locked[part], dict) for n in locked[part] | now[part] if locked[part].get(n) != now[part].get(n)] + \
           [part for part in locked if not isinstance(locked[part], dict) and locked[part] != now[part]]


def check_lock() -> list[str]:
    if not LOCK.is_file():
        return [f"{LOCK.name} is missing (python scripts/final_test.py lock)"]
    locked = e.read_json(LOCK)
    frozen = e.read_json(ROOT / "configs" / "hybrid_frozen.json")["sha256"]
    now = fingerprints()
    return differences(locked["fingerprints"], now) + [f"not as frozen: {n}" for n in frozen if frozen[n] != now["frozen"][n]] + [f"clip: {n}" for n in wrong_clips()]


def cmd_lock(args) -> int:
    if LOCK.is_file():
        raise SystemExit(f"{LOCK} exists: the test is locked already")
    if wrong := wrong_clips():
        raise SystemExit(f"clips are not as listed: {wrong}")
    LOCK.write_text(json.dumps({"_comment": "docs/PLAN_hybrid.md, amendment 2: what the one final run uses. scripts/final_test.py refuses to run with anything else.",
                                "fingerprints": fingerprints()}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(LOCK, "written;", len(clip_files()), "clips are as listed")
    return 0


# --------------------------------------------------------------------------------------------


def cmd_repeat(args) -> int:
    """The points that are there of the development suite, against gate S4's stored scores."""
    bad = same = 0
    for j in jobs("dev"):
        data, name = load("dev", j), hl.shipped_model(j.clip.content, j.clip.height)
        stored = e.read_json(S4_SCORES / f"{name}_{j.base}_{j.clip.group}.json.gz")
        if j.kind != "filter" or j.size or stored is None:
            continue
        old = {p["value"]: p for p in stored["points"][j.clip.name]}
        for p in data["points"]:
            if (o := old.get(p["value"])) is None:
                continue
            a, b = p["ours"], o["corrected"]
            ok = p["bytes"] == o["bytes"] and a["side_bytes"] == b["side_bytes"] and a["state"] == b["state"] and abs(a["psnr_yuv"] - b["psnr_yuv"]) < 1e-6 \
                and ("vmaf_neg" not in b or abs(a["vmaf_neg"] - b["vmaf_neg"]) < 1e-4)
            same, bad = same + ok, bad + (not ok)
            if not ok:
                print("DIFFERS", j.id, p["value"], p["bytes"] - o["bytes"], a["side_bytes"] - b["side_bytes"], a["psnr_yuv"] - b["psnr_yuv"])
    print(f"{same} points are the same as gate S4's, {bad} differ")
    return 1 if bad or not same else 0


def cmd_make_trial(args) -> int:
    for seed, clip in enumerate(trial_clips()["trial"]):
        write_y4m(clip, seed)
        print(clip.parts[0][0], f"{clip.width}x{clip.height}, {clip.rate} frames/s, {clip.frames} frames", flush=True)
    return 0


def cmd_streams(args) -> int:
    """x264 low-delay, CRF 32, of each group's first clip by name and of every clip with another size: the stream as a
    player gets it, for the check on both graphics chips. Its points must be the ones the run stored."""
    done, tools = set(), Tools(args.device)
    for j in jobs(args.suite):
        c = j.clip
        if j.kind != "filter" or j.base != "x264_lowdelay" or j.size or c.group in ("cuts", "long") or (c.group in done and (c.width, c.height) == (1920, 1080)):
            continue
        done.add(c.group)
        stored = next((p for p in load(args.suite, j)["points"] if p["value"] == 32), None)
        v, raw = c.video(), c.read()
        stream = encode(raw, v, c.rate, fair.ARMS[j.base], 32)
        r = tools.score(c, j.base, v, fair.split_planes(raw, v.width, v.height), hs.Coded(32, stream, decode(stream, "h264", v), v))
        if stored is None or stored["stream_sha256"] != sha(stream) or stored["ours"]["state"] != r["corrected"]["state"]:
            raise SystemExit(f"{j.id}: not the stream that was scored")
        splitter = sei.AccessUnitSplitter()
        units = [*splitter.feed(stream), *splitter.flush()]
        path = Path("C:/hybrid_scratch/web") / f"final_{args.suite}_{c.group}_{c.name}.264"
        path.write_bytes(b"".join(au if m is None else sei.insert(au, m) for au, m in zip(units, r["messages"], strict=True)))
        print(path, f"{v.width}x{v.height}, {v.frames} frames, {c.rate} frames/s", flush=True)
    return 0


def cmd_report(args) -> int:
    import final_report
    if args.suite == "final" and (args.only or args.values):
        raise SystemExit("the final report has no options")
    everything = selected(args)
    if missing := sum(not finished(args.suite, j) for j in everything):
        raise SystemExit(f"{missing} of {len(everything)} jobs are not finished: the results stay closed")
    return final_report.write({j.id: load(args.suite, j) for j in everything}, folder(args.suite), args.suite)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("jobs", "lock", "run", "report", "streams", "repeat", "make-trial"))
    ap.add_argument("--suite", choices=("final", "dev", "trial"), default="dev")
    ap.add_argument("--only", help="only jobs whose name matches this pattern")
    ap.add_argument("--values", help="not for the final run: only these CRF, QP or kbit values")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--give-up", type=int, default=20, help="stop after this many failed jobs")
    args = ap.parse_args()
    return {"jobs": cmd_jobs, "lock": cmd_lock, "run": cmd_run, "report": cmd_report, "streams": cmd_streams, "repeat": cmd_repeat, "make-trial": cmd_make_trial}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
