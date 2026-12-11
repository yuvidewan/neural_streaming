"""Training pairs for the post-filter (docs/PLAN_hybrid_pilot.md, "Training").

A pair is an x264-decoded frame and its 4:2:0 source. Each training clip is converted to 8-bit
4:2:0 BT.709 limited range, encoded with the fair protocol's exact x264 low-delay arm
(`fair.ARMS["x264_lowdelay"]`) at one or more CRFs, and decoded back.

Storage: one flat uint8 file per set (`<name>.bin`) and an index (`<name>.json`). A record is a
clip: its source frames, then its decoded frames at each of its CRFs, all flat 4:2:0:

    [source f0 .. fN-1][crf0 f0 .. fN-1][crf1 f0 .. fN-1] ...

The files go outside OneDrive (the default is C:/hybrid_scratch/pairs).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from nvc.evaluation import fair
from nvc.hybrid.filter import LEVELS, crf_level

ARM = fair.ARMS["x264_lowdelay"]


def encode_decode(raw: np.ndarray, width: int, height: int, crf: int, fps: float = 30.0,
                  threads: int = 2) -> tuple[np.ndarray, int]:
    """x264 low-delay at `crf` on flat 4:2:0 frames, decoded back. Returns (decoded flat
    uint8, stream bytes). Same arguments as fair.encode_anchor, through pipes."""
    frames = raw.size // (width * height * 3 // 2)
    stream = fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}",
                         "-r", f"{fps:g}", "-i", "-", "-frames:v", str(frames),
                         *ARM.arguments(crf), "-threads", str(threads), "-pix_fmt", "yuv420p",
                         "-f", ARM.muxer, "-"], raw.tobytes())
    decoded = np.frombuffer(fair._pipe(["-f", ARM.muxer, "-i", "-", "-f", "rawvideo",
                                        "-pix_fmt", "yuv420p", "-"], stream), dtype=np.uint8)
    if decoded.size != raw.size:
        raise RuntimeError(f"crf {crf}: decoded {decoded.size} bytes, source {raw.size}")
    return decoded, len(stream)


def encode_any(raw: np.ndarray, width: int, height: int, arm: str, value: int, fps: float,
               threads: int = 2) -> tuple[np.ndarray, int, list[float], list[bool]]:
    """Any `fair.ARMS` setting (amendment 1b) on flat 4:2:0 frames, decoded back. Returns
    (decoded flat uint8, stream bytes, each frame's mean slice QP, each frame's IDR flag), the
    last two in display order from our own header parser."""
    from nvc.hybrid import h264
    a = fair.ARMS[arm]
    frames = raw.size // (width * height * 3 // 2)
    thread_args = ["-threads", str(threads)] if a.encoder == "libx264" else []
    stream = fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}",
                         "-r", f"{fps:g}", "-i", "-", "-frames:v", str(frames),
                         *a.arguments(value), *thread_args, "-pix_fmt", "yuv420p",
                         "-f", a.muxer, "-"], raw.tobytes())
    decoded = np.frombuffer(fair._pipe(["-f", a.muxer, "-i", "-", "-f", "rawvideo",
                                        "-pix_fmt", "yuv420p", "-"], stream), dtype=np.uint8)
    pictures = h264.parse_stream(stream)
    if decoded.size != raw.size or len(pictures) != frames:
        raise RuntimeError(f"{arm} {value}: decoded {decoded.size} bytes and {len(pictures)} "
                           f"pictures, source {raw.size} bytes and {frames} frames")
    idr, seen = [], set()
    for p in pictures:
        idr.append(p.slice_type == "I" and p.idr_period not in seen)
        seen.add(p.idr_period)
    return decoded, len(stream), [float(p.qp) for p in pictures], idr


QP_FIRST = 20


def qp_level(qp: float) -> int:
    """The training label of a frame in phase 2 (addendum to amendment 1b): its own mean slice
    QP in buckets of two from QP 20, clamped to 0..14. Any encoder, any rate control."""
    return int(min(max((qp - QP_FIRST) // 2, 0), LEVELS - 1))


class PairWriter:
    """Appends records to <root>/<name>.bin and writes the index when closed. A set that was
    not closed (no "complete": true) is rebuilt from scratch by the next writer."""

    def __init__(self, root: Path, name: str, meta: dict[str, Any] | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.bin_path = self.root / f"{name}.bin"
        self.index_path = self.root / f"{name}.json"
        self.records: list[dict[str, Any]] = []
        self.meta = dict(meta or {})
        self.handle = open(self.bin_path, "wb")
        self.offset = 0

    def add(self, source: np.ndarray, decoded: list[np.ndarray], width: int, height: int,
            crfs: list[int], info: dict[str, Any] | None = None,
            versions: list[dict[str, Any]] | None = None, low: tuple[int, int] | None = None) -> None:
        """`versions` (phase 2): per decoded version {"arm", "value", "qps", "idr"}. `low`: the
        decoded versions are at this smaller (width, height), for the upscaler."""
        frame = width * height * 3 // 2
        n = source.size // frame if not source.size % frame else -1
        low_frame = frame if low is None else low[0] * low[1] * 3 // 2
        if n < 0 or any(d.size != n * low_frame for d in decoded):
            raise ValueError("source and decoded versions must be whole, equal-length clips")
        if len(decoded) != len(crfs) or (versions is not None and len(versions) != len(crfs)):
            raise ValueError("one CRF (and one version record) per decoded version")
        extra: dict[str, Any] = {}
        if versions is not None:
            extra["versions"] = versions
        if low is not None:
            extra["low_width"], extra["low_height"] = int(low[0]), int(low[1])
        self.records.append({"offset": self.offset, "width": width, "height": height,
                             "frames": n, "crfs": [int(c) for c in crfs], **extra,
                             **(info or {})})
        for part in (source, *decoded):
            self.handle.write(np.ascontiguousarray(part, dtype=np.uint8).tobytes())
            self.offset += part.size

    def close(self) -> None:
        self.handle.close()
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"complete": True, "bytes": self.offset, "meta": self.meta,
                                   "records": self.records}), encoding="utf-8")
        tmp.replace(self.index_path)


HOLDOUT_MODULUS = 20     # 1 clip in 20 (about 5%) is held out of training


def is_holdout(set_name: str, record: dict[str, Any]) -> bool:
    """Whole clips held out of training to watch for overfitting (amendment 1): fixed by a
    hash of the set and clip name, so the split never depends on any result."""
    import zlib
    if "held_out" in record:                      # phase 2: screen and animation, by index
        return bool(record["held_out"])
    key = record.get("holdout_key") or f"{set_name}/{record.get('clip', record['offset'])}"
    return zlib.crc32(key.encode()) % HOLDOUT_MODULUS == 0


def is_complete(root: Path, name: str) -> bool:
    path = Path(root) / f"{name}.json"
    if not path.is_file() or not (Path(root) / f"{name}.bin").is_file():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8")).get("complete"))


class PairDataset:
    """Random aligned crops of (decoded, source) frames from finished pair sets.

    One item = one frame of one decoded version, uniformly over every frame of every version.
    The crop's corner is a multiple of `align` luma pixels (16: the macroblock grid, so the
    filter always sees H.264's block edges at the same phase as at evaluation, where frames
    start at 0), with a random horizontal flip. Returns (luma uint8 [2, c, c] = source,
    decoded; chroma uint8 [4, c/2, c/2] = source U, V, decoded U, V; level int)."""

    def __init__(self, root: Path, names: Iterable[str], crop: int = 256, align: int = 16,
                 holdout: str | None = None, temporal: bool = False) -> None:
        """`holdout`: None = every clip, "exclude" = training clips only, "only" = the
        held-out clips only (see `is_holdout`). `temporal`: also return the previous decoded
        frame of the same version (the frame itself at the first frame and at IDR frames)."""
        self.temporal = temporal
        if holdout not in (None, "exclude", "only"):
            raise ValueError(f"holdout must be None, 'exclude' or 'only', got {holdout!r}")
        self.root, self.names, self.crop, self.align = Path(root), list(names), crop, align
        self.items: list[tuple[int, int, dict[str, Any]]] = []     # (set, version, record)
        counts = []
        for s, name in enumerate(self.names):
            if not is_complete(self.root, name):
                raise FileNotFoundError(f"pair set {name} in {self.root} is not complete")
            index = json.loads((self.root / f"{name}.json").read_text(encoding="utf-8"))
            for record in index["records"]:
                if record["width"] < crop or record["height"] < crop or "low_width" in record:
                    continue
                if holdout is not None and is_holdout(name, record) != (holdout == "only"):
                    continue
                for version in range(len(record["crfs"])):
                    self.items.append((s, version, record))
                    counts.append(record["frames"])
        if not self.items:
            raise ValueError("no record is large enough for the crop")
        self.cumulative = np.cumsum(counts)
        self._files: dict[int, Any] = {}

    def __len__(self) -> int:
        return int(self.cumulative[-1])

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_files"] = {}         # each DataLoader worker opens its own
        return state

    # The pair files are read, not memory-mapped: mapped pages stay counted in each worker's
    # memory, and on 2026-12-11 four workers at about 3.5 GB each left the PC with 0.1 GB of free
    # RAM (errors 1450 in the loader and GPU errors in training). Read pages go to the Windows
    # file cache, which is given back whenever memory is needed. The crops are the same bytes.
    def _rows(self, s: int, offset: int, stride: int, row0: int, row1: int) -> np.ndarray:
        """Rows row0..row1 (exclusive) of the plane of `stride`-byte rows at byte `offset`."""
        if s not in self._files:
            self._files[s] = open(self.root / f"{self.names[s]}.bin", "rb")
        fh = self._files[s]
        fh.seek(offset + row0 * stride)
        size = (row1 - row0) * stride
        buf = fh.read(size)
        if len(buf) != size:
            raise EOFError(f"pair set {self.names[s]}: {len(buf)} of {size} bytes at {offset}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(row1 - row0, stride)

    def _crop(self, s: int, base: int, fw: int, fh: int, yy: int, xx: int, cc: int,
              flip: bool) -> list[np.ndarray]:
        """Y, U, V crops (cc luma pixels from luma (yy, xx)) of the fw x fh 4:2:0 frame at byte
        `base`, flipped left-right if asked; the same views `fair.split_planes` would give."""
        luma, chroma, half = fw * fh, (fw // 2) * (fh // 2), fw // 2
        r0, r1, c0, c1 = yy // 2, (yy + cc) // 2, xx // 2, (xx + cc) // 2
        out = [self._rows(s, base, fw, yy, yy + cc)[:, xx:xx + cc],
               self._rows(s, base + luma, half, r0, r1)[:, c0:c1],
               self._rows(s, base + luma + chroma, half, r0, r1)[:, c0:c1]]
        return [p[:, ::-1] if flip else p for p in out]

    def __getitem__(self, index: int):
        import torch
        item = int(np.searchsorted(self.cumulative, index, side="right"))
        f = index - (int(self.cumulative[item - 1]) if item else 0)
        s, version, record = self.items[item]
        w, h, n = record["width"], record["height"], record["frames"]
        frame = w * h * 3 // 2
        start = record["offset"] + ((1 + version) * n + f) * frame
        c, a = self.crop, self.align
        y0 = random.randint(0, (h - c) // a) * a
        x0 = random.randint(0, (w - c) // a) * a
        flip = random.random() < 0.5

        def cut(base):
            return self._crop(s, base, w, h, y0, x0, c, flip)

        ys, us, vs = cut(record["offset"] + f * frame)
        yd, ud, vd = cut(start)
        lumas, chromas = [ys, yd], [us, vs, ud, vd]
        info = record["versions"][version] if "versions" in record else None
        if self.temporal:
            g = f if f == 0 or (info is not None and info["idr"][f]) else f - 1
            yp, up, vp = cut(start + (g - f) * frame)
            lumas.append(yp)
            chromas += [up, vp]
        luma = torch.from_numpy(np.ascontiguousarray(np.stack(lumas)))
        chroma = torch.from_numpy(np.ascontiguousarray(np.stack(chromas)))
        level = qp_level(info["qps"][f]) if info is not None else crf_level(record["crfs"][version])
        return luma, chroma, level


class UpPairDataset(PairDataset):
    """The upscaler's pairs (amendment 1b-2): records with `low_width`, whose decoded versions
    are half-size. One item = one frame of one version: an aligned crop of `crop` full-size
    pixels (corner on a 32-pixel grid, the half-size frame's macroblock grid) and the matching
    half-size crop, with a random horizontal flip. Returns (source luma uint8 [1, c, c],
    half-size decoded luma [1, c/2, c/2], source chroma [2, c/2, c/2], half-size decoded chroma
    [2, c/4, c/4], level)."""

    def __init__(self, root: Path, names: Iterable[str], crop: int = 256,
                 holdout: str | None = None) -> None:
        self.temporal = False
        self.root, self.names, self.crop, self.align = Path(root), list(names), crop, 32
        self.items = []
        counts = []
        for s, name in enumerate(self.names):
            if not is_complete(self.root, name):
                raise FileNotFoundError(f"pair set {name} in {self.root} is not complete")
            index = json.loads((self.root / f"{name}.json").read_text(encoding="utf-8"))
            for record in index["records"]:
                if "low_width" not in record or record["width"] < crop or record["height"] < crop:
                    continue
                if holdout is not None and is_holdout(name, record) != (holdout == "only"):
                    continue
                for version in range(len(record["crfs"])):
                    self.items.append((s, version, record))
                    counts.append(record["frames"])
        if not self.items:
            raise ValueError("no upscaler record is large enough for the crop")
        self.cumulative = np.cumsum(counts)
        self._files = {}

    def __getitem__(self, index: int):
        import torch
        item = int(np.searchsorted(self.cumulative, index, side="right"))
        f = index - (int(self.cumulative[item - 1]) if item else 0)
        s, version, record = self.items[item]
        w, h, n = record["width"], record["height"], record["frames"]
        lw, lh = record["low_width"], record["low_height"]
        frame, low = w * h * 3 // 2, lw * lh * 3 // 2
        start = record["offset"] + n * frame + (version * n + f) * low
        c, a = self.crop, self.align
        y0 = random.randint(0, (h - c) // a) * a
        x0 = random.randint(0, (w - c) // a) * a
        flip = random.random() < 0.5

        def cut(base, fw, fh, scale):
            out = self._crop(s, base, fw, fh, y0 // scale, x0 // scale, c // scale, flip)
            return [np.ascontiguousarray(p) for p in out]

        ys, us, vs = cut(record["offset"] + f * frame, w, h, 1)
        yd, ud, vd = cut(start, lw, lh, 2)
        level = qp_level(record["versions"][version]["qps"][f])
        return (torch.from_numpy(ys[None]), torch.from_numpy(yd[None]),
                torch.from_numpy(np.stack([us, vs])), torch.from_numpy(np.stack([ud, vd])), level)
