"""The live sender (docs/PLAN_hybrid.md, "What gets built", and gate H6).

Frames come in at the stream's frame rate (from a file, looped), go through a normal H.264
encoder (ffmpeg; NVENC for gate H6), and come out as an H.264 stream carrying the side message:

    source frames --> encoder --> access units --+--> decoder --> decoded frames --+
                                                 |                                 |
                                                 +--> [level rule on the GPU] <----+---- source
                                                          |
                                                 access unit + SEI (at IDR frames and level
                                                 changes) --> stream out

For every frame the sender reads the QP from its slice headers, predicts a level with the
model's QP-to-level map, filters its own decoded frame at the predicted level and its two
neighbours with the exact integer filter (`fastint`), scores them and "off" against the source
(6:1:1 PSNR, the H1 rule), and puts the winner and the CRC-32 of the decoded frame in the SEI
message when it is due. `CorrectingRule` does more (docs/PLAN_more_savings.md, steps 1, 2a, 2b):
it changes the level only when that is worth the message, and corrects the filter's last layer
from the frames already sent. The stream must have no B-frames (decode order = display order).

Timing per frame: "in" is the frame's capture time (its slot at the frame rate when paced; the
time it was handed to the encoder when unpaced) and "out" is when its access unit, SEI
included, has been written. Gate H6: 1080p30 for 5 minutes, at least 30 frames/s sustained,
under 2 s from in to out, with a fixed load on the GPU.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from nvc.evaluation import fair
from nvc.hybrid import correction, h264, sei, sender
from nvc.hybrid.filter import OFF, _plane_psnr

SLICE_PREFIX = 256           # bytes of each slice NAL kept for reading its header


@dataclass
class LiveConfig:
    sources: list[Path]                  # raw 4:2:0 files of width x height, looped
    width: int
    height: int
    fps: float = 30.0
    frames: int = 9000                   # frames to send
    base: str = "nvenc_cbr"              # fair.ARMS key
    value: int = 6000                    # CRF / QP / kbit/s, as the arm takes it
    extra_encoder_args: list[str] = field(default_factory=list)
    paced: bool = True
    ffmpeg: str = "ffmpeg"


def encoder_command(cfg: LiveConfig) -> list[str]:
    arm = fair.ARMS[cfg.base]
    args = [cfg.ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", f"{cfg.width}x{cfg.height}", "-r", f"{cfg.fps:g}", "-i", "pipe:0",
            *arm.arguments(cfg.value)]
    if arm.encoder == "h264_nvenc":
        args += ["-zerolatency", "1", "-delay", "0"]      # no output buffering in the encoder
    return args + list(cfg.extra_encoder_args) + ["-flush_packets", "1", "-f", "h264", "pipe:1"]


def decoder_command(cfg: LiveConfig) -> list[str]:
    """Software H.264 decode, one thread (no frame-threading delay), small probe. Not
    `-fflags nobuffer`: it drops the packets read while probing (19 of 75 frames came out)."""
    return [cfg.ffmpeg, "-hide_banner", "-loglevel", "error", "-probesize", "32",
            "-analyzeduration", "0", "-flags", "low_delay", "-threads", "1",
            "-f", "h264", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-flush_packets", "1", "pipe:1"]


class FrameSource:
    """Raw 4:2:0 frames from files, looped in order."""

    def __init__(self, paths: list[Path], width: int, height: int) -> None:
        self.size = width * height * 3 // 2
        self.w, self.h = width, height
        self.maps = [np.memmap(p, dtype=np.uint8, mode="r") for p in paths]
        self.counts = [len(m) // self.size for m in self.maps]
        self.total = sum(self.counts)

    def flat(self, i: int) -> np.ndarray:
        i %= self.total
        for m, n in zip(self.maps, self.counts):
            if i < n:
                return m[i * self.size:(i + 1) * self.size]
            i -= n
        raise IndexError(i)

    def planes(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return split_planes(np.array(self.flat(i)), self.w, self.h)       # a writable copy


def split_planes(flat: np.ndarray, w: int, h: int):
    ys, cs = w * h, (w // 2) * (h // 2)
    return (flat[:ys].reshape(h, w), flat[ys:ys + cs].reshape(h // 2, w // 2),
            flat[ys + cs:ys + 2 * cs].reshape(h // 2, w // 2))


class SliceInfo:
    """QP and slice type of each access unit, from its slice headers (the latest SPS and PPS
    are kept; only the first bytes of each slice NAL are read)."""

    def __init__(self) -> None:
        self.params: dict[int, bytes] = {}

    def __call__(self, au: bytes) -> h264.Picture:
        nals = sei.split_nals(au)
        for n in nals:
            if sei.nal_type(n) in (7, 8):
                self.params[sei.nal_type(n)] = n
        head = [n for n in nals if sei.nal_type(n) in (7, 8)] or [self.params[t] for t in (7, 8)]
        slices = [n for n in nals if sei.nal_type(n) in (1, 5)]
        for prefix in (SLICE_PREFIX, None):
            try:
                data = b"".join(sei.START + n for n in head + [s if prefix is None else s[:prefix]
                                                                for s in slices])
                pics = h264.parse_stream(data)
                if len(pics) == 1:
                    return pics[0]
            except (IndexError, ValueError):
                if prefix is None:
                    raise
        raise ValueError("access unit is not one picture")


class LevelRule:
    """The sender rule (gate H1) on the exact integer filter: candidates around the level the
    QP map predicts, scored with "off" against the source; the H1 tie rule."""

    def __init__(self, fast, table: list[int], device) -> None:
        self.fast, self.table, self.device = fast, table, torch.device(device)

    @torch.no_grad()
    def __call__(self, src, dec, qp: float) -> tuple[int, list[int]]:
        tried = sender.candidates(sender.predicted_level(self.table, qp))
        k = len(tried)
        d = [torch.from_numpy(np.ascontiguousarray(p)).to(self.device)[None, None] for p in dec]
        s = [torch.from_numpy(np.ascontiguousarray(p)).to(self.device)[None, None] for p in src]
        out = self.fast.forward(*[p.expand(k, -1, -1, -1) for p in d],
                                torch.tensor(tried, device=self.device))
        cand = [torch.cat([o, x], 0) for o, x in zip(out, d)]
        psnr = torch.stack([_plane_psnr(a.expand(k + 1, -1, -1, -1), c) for a, c in zip(s, cand)], 1)
        psnr = psnr.cpu()
        scores = {lv: sender.weighted(psnr[i]) for i, lv in enumerate(tried)}
        scores[OFF] = sender.weighted(psnr[k])
        return sender.pick(scores), tried


class GpuLevelRule:
    """The same rule on the player's WebGPU filter (`wgpu_filter.GpuFilter`): one submission
    filters the frame at the candidate levels and sums each candidate's and "off"'s squared
    error against the source on the GPU. Takes flat tight I420 frames."""

    flat = True

    def __init__(self, gpu_filter, table: list[int]) -> None:
        self.gf, self.table = gpu_filter, table

    def __call__(self, src, dec, qp: float) -> tuple[int, list[int]]:
        from nvc.hybrid.wgpu_filter import psnr_from_sse
        tried = sender.candidates(sender.predicted_level(self.table, qp))
        psnr = psnr_from_sse(self.gf.scores(src, dec, tried), self.gf.w, self.gf.h)
        scores = {lv: sender.weighted(psnr[i]) for i, lv in enumerate(tried)}
        scores[OFF] = sender.weighted(psnr[len(tried)])
        return sender.pick(scores), tried


class CorrectingRule:
    """The sender of docs/PLAN_more_savings.md: `correction.SenderRules` (the scorer's own class) on
    the WebGPU filter. `gpu_filter` needs 4 slots and `corrections=True`. Returns (state, levels
    tried, message or None); `after`, once the frame is out, starts the sums for the next ones."""

    flat = messages = True

    def __init__(self, gpu_filter, table: list[int], version: int, units, fps: float) -> None:
        self.gf, self.table, self.units = gpu_filter, table, np.asarray(units)
        self.rules = correction.SenderRules(version, self.units, fps)
        self.before, self.at, self.best = None, 0, 0         # `at`: where the correction in force is loaded
        gpu_filter.finish_sums()                             # those of another stream's last frame, if any

    def _luma(self, flat: np.ndarray) -> np.ndarray:
        return flat[:self.gf.w * self.gf.h].reshape(self.gf.h, self.gf.w)[::4, ::4].astype(np.int16)

    @property
    def in_force(self) -> bytes:
        return self.rules.held[0] if self.rules.held else b""

    def __call__(self, src, dec, qp: float, key: bool, crc: Callable[[], int], size: int
                 ) -> tuple[int, list[int], bytes | None]:
        from nvc.hybrid.wgpu_filter import psnr_from_sse
        gf, rules = self.gf, self.rules
        sums = gf.finish_sums()
        if sums is not None:
            rules.add(*sums)
        y = self._luma(dec)
        if self.before is not None:
            rules.moved(float(np.abs(y - self.before).mean()))
        self.before = y
        tried = sender.candidates(sender.predicted_level(self.table, qp))
        levels = rules.levels(tried)
        new, tails = rules.propose(), (self.at,) if rules.held else ()
        if new is not None:
            q, step = correction.decode(new[0], gf.features)            # what the player gets
            gf.load_tail(1 - self.at, correction.fold(gf.tail, q, step, self.units))
            tails += (1 - self.at,)
        plain, corrected = gf.scores_with(src, dec, levels, tails)

        def points(sse) -> list[float]:
            return [sender.weighted(p) for p in psnr_from_sse(sse, gf.w, gf.h)]
        base = dict(zip([*levels, OFF], points(plain)))
        by_tail = {t: dict(zip(levels, points(x))) for t, x in zip(tails, corrected)}
        state, message = rules.decide(key, crc, size, base, by_tail.get(self.at, {}) if rules.held else {},
                                      by_tail[1 - self.at] if new is not None else {})
        if rules.new_taken:
            self.at = 1 - self.at
        self.best = levels.index(max(tried, key=lambda lv: base[lv]))
        return state, levels, message

    def after(self) -> None:
        self.gf.start_sums(self.best)


def _read_exact(stream, n: int) -> bytearray | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def run(cfg: LiveConfig, rule: Callable, version: int, out_path: Path,
        on_frame: Callable[[dict], None] | None = None,
        tee: Callable[[bytes], None] | None = None,
        on_start: Callable[[float], None] | None = None) -> dict[str, Any]:
    """Send `cfg.frames` frames. `rule(src_planes, dec_planes, qp) -> (level, tried)`, or a
    `CorrectingRule`, which also makes the messages. Writes
    the stream to `out_path` and hands each finished access unit to `tee` (e.g. a live muxer);
    `on_start(t0)` is told the capture time of frame 0 (perf_counter) just before it, so that
    sound can be captured on the same clock; returns the per-frame records, a summary and the clock (times in the records are seconds
    after `t0` on perf_counter; wall time = t0 + t + wall_minus_perf)."""
    src = FrameSource(cfg.sources, cfg.width, cfg.height)
    size = src.size
    enc = subprocess.Popen(encoder_command(cfg), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    dec = subprocess.Popen(decoder_command(cfg), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    aus: queue.Queue = queue.Queue()
    frames: queue.Queue = queue.Queue(maxsize=240)
    t_in = [0.0] * cfg.frames
    errors: list[BaseException] = []
    t0 = time.perf_counter() + 0.5
    wall_minus_perf = time.time() - time.perf_counter()

    def feed() -> None:
        try:
            for i in range(cfg.frames):
                slot = t0 + i / cfg.fps
                if cfg.paced:
                    wait = slot - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                    t_in[i] = slot
                else:
                    t_in[i] = time.perf_counter()
                enc.stdin.write(src.flat(i).tobytes())
                enc.stdin.flush()
        except BaseException as err:  # noqa: BLE001
            errors.append(err)
        finally:
            try:
                enc.stdin.close()
            except OSError:
                pass

    def split() -> None:
        sp = sei.AccessUnitSplitter()
        try:
            while True:
                chunk = enc.stdout.read1(1 << 16)          # whatever has arrived
                done = not chunk
                for au in (sp.flush() if done else sp.feed(chunk)):
                    dec.stdin.write(au)
                    dec.stdin.flush()
                    aus.put((au, time.perf_counter()))
                if done:
                    break
        except BaseException as err:  # noqa: BLE001
            errors.append(err)
        finally:
            aus.put(None)
            try:
                dec.stdin.close()
            except OSError:
                pass

    def decode() -> None:
        try:
            while True:
                data = _read_exact(dec.stdout, size)
                if data is None:
                    break
                frames.put((np.frombuffer(data, np.uint8), time.perf_counter()))
        except BaseException as err:  # noqa: BLE001
            errors.append(err)
        finally:
            frames.put(None)

    threads = [threading.Thread(target=f, daemon=True) for f in (feed, split, decode)]
    if on_start is not None:
        on_start(t0)
    for t in threads:
        t.start()
    info = SliceInfo()
    schedule = sei.SideSchedule()
    corrects = getattr(rule, "messages", False)
    records = []
    with open(out_path, "wb", buffering=0) as out:
        for i in range(cfg.frames):
            item = aus.get()
            frame = frames.get()
            if item is None or frame is None:
                errors.append(RuntimeError(f"stream ended after {i} frames"))
                break
            au, t_au = item
            flat, t_dec = frame
            pic = info(au)
            if pic.slice_type == "B":
                raise RuntimeError("the live sender needs a stream without B-frames")
            dec_planes = split_planes(flat, cfg.width, cfg.height)
            idr, msg, used = sei.is_idr(au), None, None
            t_rule = time.perf_counter()
            if corrects:
                level, tried, msg = rule(src.flat(i), flat, pic.qp, idr, lambda p=dec_planes: sei.frame_crc(*p), len(au))
                used = zlib.crc32(rule.in_force) if level != OFF and level & correction.CORRECTED else None
            elif getattr(rule, "flat", False):
                level, tried = rule(src.flat(i), flat, pic.qp)
            else:
                level, tried = rule(src.planes(i), dec_planes, pic.qp)
            t_rule = time.perf_counter() - t_rule
            if not corrects and schedule.due(idr, level):
                msg = sei.sei_nal(version, level, sei.frame_crc(*dec_planes))
            side = 0
            if msg is not None:
                au = sei.insert(au, msg)
                side = len(msg)
            out.write(au)
            if tee is not None:
                tee(au)
            t_out = time.perf_counter()
            if corrects:
                rule.after()
            rec = {"i": i, "in": t_in[i] - t0, "au": t_au - t0, "decoded": t_dec - t0, "out": t_out - t0,
                   "latency": t_out - t_in[i], "rule_ms": 1000 * t_rule, "qp": pic.qp, "type": pic.slice_type,
                   "idr": idr, "level": level, "tried": tried, "bytes": len(au), "side": side}
            if corrects:
                rec["correction"] = used
            records.append(rec)
            if on_frame is not None:
                on_frame(rec)
    for t in threads:
        t.join(timeout=10)
    for p in (enc, dec):
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    if errors:
        raise RuntimeError(f"live sender failed: {errors[0]!r}") from errors[0]
    return {"records": records, "summary": summarize(records, cfg),
            "encoder": encoder_command(cfg), "decoder": decoder_command(cfg),
            "clock": {"t0_perf": t0, "wall_minus_perf": wall_minus_perf}}


def summarize(records: list[dict], cfg: LiveConfig, window: float = 10.0) -> dict[str, Any]:
    if not records:
        return {"frames": 0}
    lat = np.array([r["latency"] for r in records])
    outs = np.array([r["out"] for r in records])
    start = records[0]["in"]
    span = outs[-1] - start
    edges = np.arange(start, outs[-1] + 1e-9, window)
    full = edges[:-1] if len(edges) > 1 else edges
    counts = [int(((outs >= a) & (outs < a + window)).sum()) for a in full
              if a + window <= outs[-1]]
    total_bytes = sum(r["bytes"] for r in records)
    return {"frames": len(records), "paced": cfg.paced, "fps_target": cfg.fps,
            "span_s": float(span), "throughput_fps": float(len(records) / span) if span > 0 else None,
            "window_s": window, "min_window_fps": (min(counts) / window) if counts else None,
            "latency_median_s": float(np.median(lat)), "latency_p99_s": float(np.percentile(lat, 99)),
            "latency_max_s": float(lat.max()),
            "rule_ms_median": float(np.median([r["rule_ms"] for r in records])),
            "rule_ms_p99": float(np.percentile([r["rule_ms"] for r in records], 99)),
            "kbit_per_s": 8 * total_bytes / 1000 / (len(records) / cfg.fps),
            "side_bytes": sum(r["side"] for r in records),
            "side_messages": sum(1 for r in records if r["side"]),
            "levels": {str(k): sum(1 for r in records if r["level"] == k)
                       for k in sorted({r["level"] for r in records})}}


def check_stream(stream: bytes, width: int, height: int, ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """What a player sees: decode the sent stream (ffmpeg), track the level from the SEI
    messages (a frame without one keeps the last level; + 16 with a correction, whose CRC-32 is in
    `corrections`) and check every message's CRC against the decoded frame. Frames are decoded and checked one at a time (a 5-minute 1080p stream is
    28 GB decoded: holding it all ran the PC out of memory on 2026-12-18)."""
    sp = sei.AccessUnitSplitter()
    units = sp.feed(stream) + sp.flush()
    sides = [sei.read_side(au) for au in units]
    proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-",
                             "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def feed() -> None:
        try:
            for i in range(0, len(stream), 1 << 20):
                proc.stdin.write(stream[i:i + (1 << 20)])
        except OSError:
            pass
        finally:
            proc.stdin.close()

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    size = width * height * 3 // 2
    n = bad_crc = 0
    while True:
        data = _read_exact(proc.stdout, size)
        if data is None:
            break
        side = sides[n] if n < len(sides) else None
        if side is not None and side.crc != sei.frame_crc(*split_planes(np.frombuffer(data, np.uint8), width, height)):
            bad_crc += 1
        n += 1
    writer.join()
    proc.wait()
    levels, corrections, unknown, tracker = [], [], 0, sei.Tracker()
    for au, side in zip(units, sides):
        now = tracker.next(side, sei.is_idr(au))
        levels.append(None if now is None else now.level + (correction.CORRECTED if now.ident else 0))
        corrections.append(zlib.crc32(now.data) if now is not None and now.ident and now.data else None)
        unknown += now is not None and now.unknown
    return {"access_units": len(units), "decoded_frames": n,
            "messages": sum(1 for x in sides if x is not None), "crc_mismatches": bad_crc,
            "unknown_corrections": unknown, "levels": levels, "corrections": corrections}


def write_report(path: Path, result: dict[str, Any], extra: dict[str, Any]) -> None:
    body = {**extra, "summary": result["summary"], "encoder": result["encoder"],
            "decoder": result["decoder"], "clock": result.get("clock"), "records": result["records"]}
    Path(path).write_text(json.dumps(body, indent=1), encoding="utf-8")
