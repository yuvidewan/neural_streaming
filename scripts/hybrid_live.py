"""Gate H6, the live sender (docs/PLAN_hybrid.md): 1080p30 from a file through NVENC, the level
choice and SEI insertion, for 5 minutes, while a fixed load uses about half of the GPU. Bar:
30 frames/s or more sustained, under 2 s from frame in to stream out.

    python scripts/hybrid_live.py load --seconds 400        # the fixed GPU load (own process)
    python scripts/hybrid_live.py run --name h6 [--unpaced --seconds 60]
    python scripts/hybrid_live.py verdict

`run` sends the four 1080p camera development videos, played back to back in a loop at
30 frames/s, through `nvc.hybrid.live` with the filter shipped for that content (`--content`,
SHIPPED below; 720 lines or less use SMALL) or the one named with
`--model`, and its NVENC QP-to-level map, writes the stream to C:/hybrid_scratch/h6 and a
report (every frame's timing, level and size, and what a player sees: decoded frames, SEI
messages, CRC checks) to outputs/p20_hybrid_phase3/<name>.json (h6, h6_unpaced; the load's
measurement in h6_load.json).

`load` keeps the GPU busy about half the time: fp16 matrix products for 50 ms of every 100 ms.
It samples nvidia-smi once a second and writes the mean utilisation it measured. It is measured
alone first for 30 s (h6_load_alone.json: it must read 40-60%), then runs through the sender's
run (h6_load.json, which then includes the sender's own GPU work).

Gate H6 was run with the shipped pilot of that day: to repeat it, add `--model pilot`.

The shipped filters send corrections of their last layer (docs/PLAN_more_savings.md, step 2b;
`--levels-only`: the messages of before). That step's sender test is H6's with the shipped camera
filter of that day: `run --name s2b --model pilot_fix`, then `verdict --name s2b --model pilot_fix`.

`run --live URL --audio beeps|FILE` streams sound with the picture (phase 3, live sound): handed
over in 10 ms blocks on the frames' clock, as a microphone would, and encoded as AAC by the live
muxer; a sample and a frame captured at the same time carry the same timestamp.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hybrid import load_tables  # noqa: E402
from nvc.hybrid import fastint, live, mpegts, sender  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "p20_hybrid_phase3"
STREAMS = Path("C:/hybrid_scratch/h6")
SOURCES = [Path(f"C:/pilot_scratch/dev/{v}_1920x1080_50fps_96f.yuv")
           for v in ("CityAlley", "FlowerKids", "RaceNight", "SunBath")]
# filter -> (its integer tables, its version in the side message: web/hybrid/models.json)
MODELS = {"s3_c": ("C:/hybrid_scratch/s3_c/int_tables.npz", 10),         # trial C of docs/PLAN_more_savings.md, step 3
          "pilot_fix": ("C:/hybrid_scratch/h2_fix/int_tables.npz", 9),    # shipped until 2026-12-28
          "full_fix": ("C:/hybrid_scratch/v2_full_fix/int_tables.npz", 8),
          "light_fix": ("C:/hybrid_scratch/v2_light_fix/int_tables.npz", 11),
          "light": ("C:/hybrid_scratch/v2_light/int_tables.npz", 2),      # light v2, shipped until 2026-12-29
          "pilot": ("C:/hybrid_scratch/h2_int/int_tables.npz", 6),        # shipped until 2026-12-23
          "full": ("C:/hybrid_scratch/v2_full/int_tables.npz", 1)}        # shipped until 2026-12-23
WEB_MODELS = {"s3_c": "model_s3_c", "pilot_fix": "model_pilot_fix", "full_fix": "model_full_fix",
              "light_fix": "model_light_fix", "light": "model_light",
              "pilot": "model", "full": "model_full"}                     # the player's files
# the filters shipped above 720 lines, by the source type the streaming app knows (decisions of
# 2026-12-23: full_fix for full v2, and of 2026-12-27: trial C for pilot_fix, once its four checks
# had passed, 2026-12-28)
SHIPPED = {"camera": "s3_c", "screen": "full_fix", "animation": "full_fix"}
# every source of 720 lines or less: light_fix for light v2, decision of 2026-12-29, with four of its five checks
# passed and VMAF NEG missed by 0.016 points (docs/PLAN_more_savings.md, last section)
SMALL = "light_fix"
MAP_BASE = {"nvenc_cbr": "nvenc_lowlatency", "nvenc_lowlatency": "nvenc_lowlatency"}
LATENCY_BAR_S = 2.0
FPS = 30.0


def shipped_model(content: str, height: int) -> str:
    return SMALL if height <= 720 else SHIPPED[content]


def gpu_utilisation() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


AUDIO_RATE = 48000
AUDIO_BLOCK = 480            # 10 ms, as a capture device hands sound over
AAC_PRIMING = 1024           # samples the AAC encoder puts before the first real one


def beeps(seconds: float) -> str:
    """ffmpeg's lavfi source of the test sound: 1 kHz for 50 ms at every whole second."""
    return f"aevalsrc=0.3*sin(2*PI*1000*t)*lt(mod(t\\,1)\\,0.05):s={AUDIO_RATE}:d={seconds:.6f}"


def pcm_command(audio: str, seconds: float) -> list[str]:
    """`audio` ('beeps' or a file, looped) as 48 kHz stereo 16-bit samples, `seconds` long."""
    source = (["-f", "lavfi", "-i", beeps(seconds)] if audio == "beeps" else
              ["-stream_loop", "-1", "-i", str(audio), "-t", f"{seconds:.6f}"])
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", *source, "-map", "0:a", "-ac", "2",
            "-ar", str(AUDIO_RATE), "-f", "s16le", "pipe:1"]


class LiveOut:
    """The sent access units, muxed into MPEG-TS as they come (ffmpeg, video copied, PTS = frame
    index x 90000 / fps, no mux delay) and streamed to the relay (POST <url>, chunked).

    With `audio`, `start(t0)` begins handing over its samples in 10 ms blocks, each when its last
    sample would have been captured (sample n at t0 + n / 48000, frame i at t0 + i / fps), to a
    second ffmpeg that encodes them as AAC. Its packets go into the stream as they come (see
    `nvc.hybrid.mpegts`): the picture never waits for the sound. The AAC encoder puts 1,024
    samples before the first one, at a negative timestamp, and its muxer would move every
    timestamp up to make room: so the first 1,024 samples are left out and the rest keep their
    own timestamps."""

    AUDIO_PID = 0x200                        # the video is on ffmpeg's first PID, 0x100

    def __init__(self, url: str, fps: float, audio: str | None = None, seconds: float = 0.0,
                 paced: bool = True) -> None:
        import http.client
        from urllib.parse import urlparse
        u = urlparse(url)
        self.conn = http.client.HTTPConnection(u.hostname, u.port or 80)
        self.conn.putrequest("POST", u.path)
        self.conn.putheader("Transfer-Encoding", "chunked")
        self.conn.putheader("Content-Type", "video/mp2t")
        self.conn.endheaders()
        self.lock = threading.Lock()             # one chunk at a time into the connection
        self.sent = 0
        self.audio, self.seconds, self.paced = audio, seconds, paced
        self.audio_samples = 0
        self.audio_late_s = 0.0                  # the latest block, after its capture time
        self.audio_error: BaseException | None = None
        self.held: list[bytes] | None = []       # sound from before the stream's first packets
        quiet = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        no_delay = ["-muxdelay", "0", "-muxpreload", "0", "-flush_packets", "1", "-f", "mpegts"]
        self.mux = subprocess.Popen([*quiet, "-fflags", "+genpts", "-probesize", "32", "-analyzeduration", "0",
                                     "-r", f"{fps:g}", "-f", "h264", "-i", "pipe:0", "-c:v", "copy",
                                     *no_delay, "pipe:1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.threads = [threading.Thread(target=self._push, daemon=True)]
        self.sound = None
        if audio:
            self.sound = subprocess.Popen([*quiet, "-f", "s16le", "-ar", str(AUDIO_RATE), "-ac", "2",
                                           "-i", "pipe:0", "-af", f"asetpts=N+{AAC_PRIMING}",
                                           "-c:a", "aac", "-b:a", "128k", "-mpegts_start_pid",
                                           str(self.AUDIO_PID), *no_delay, "pipe:1"],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.threads.append(threading.Thread(target=self._push_sound, daemon=True))
        for t in self.threads:
            t.start()

    def _send(self, b: bytes) -> None:
        self.conn.send(f"{len(b):x}\r\n".encode() + b + b"\r\n")
        self.sent += len(b)

    def _push(self) -> None:
        packets, table = mpegts.Packets(), -1
        while True:
            b = self.mux.stdout.read1(1 << 16)
            if not b:
                break
            if self.audio:                       # whole packets, the PMT with the sound in it
                out = packets(b)
                for i, k in enumerate(out):
                    if mpegts.pid(k) == 0:
                        table = mpegts.pmt_pid(k)
                    elif mpegts.pid(k) == table:
                        out[i] = mpegts.add_stream(k, self.AUDIO_PID)
                b = b"".join(out)
            if not b:
                continue
            with self.lock:
                self._send(b + b"".join(self.held or []))
                self.held = None

    def _push_sound(self) -> None:
        packets = mpegts.Packets()
        while True:
            b = self.sound.stdout.read1(1 << 16)
            if not b:
                break
            b = b"".join(k for k in packets(b) if mpegts.pid(k) == self.AUDIO_PID)
            with self.lock:
                if self.held is not None:
                    self.held.append(b)
                elif b:
                    self._send(b)

    def start(self, t0: float) -> None:
        if self.audio:
            self.threads.append(threading.Thread(target=self._capture, args=(t0,), daemon=True))
            self.threads[-1].start()

    def _capture(self, t0: float) -> None:
        pcm = subprocess.Popen(pcm_command(self.audio, self.seconds), stdout=subprocess.PIPE)
        try:
            n = len(pcm.stdout.read(4 * AAC_PRIMING)) // 4
            while True:
                block = pcm.stdout.read(4 * AUDIO_BLOCK)
                if not block:
                    break
                n += len(block) // 4
                captured = t0 + n / AUDIO_RATE
                wait = captured - time.perf_counter()
                if self.paced and wait > 0:
                    time.sleep(wait)
                self.sound.stdin.write(block)
                self.sound.stdin.flush()
                self.audio_samples = n
                if self.paced:
                    self.audio_late_s = max(self.audio_late_s, time.perf_counter() - captured)
        except OSError as err:
            self.audio_error = err
        finally:
            pcm.kill()
            pcm.wait()
            pcm.stdout.close()
            try:
                self.sound.stdin.close()
            except OSError:
                pass

    def __call__(self, au: bytes) -> None:
        self.mux.stdin.write(au)
        self.mux.stdin.flush()

    def close(self) -> int:
        self.mux.stdin.close()
        self.mux.wait()
        for t in self.threads:                   # the sound is as long as the video
            t.join(timeout=30)
        if self.sound is not None:
            self.sound.kill()                    # already gone, unless a thread hangs
            self.sound.wait()
        with self.lock:
            self.conn.send(b"0\r\n\r\n")
        answer = self.conn.getresponse()
        answer.read()                            # closing with it unread resets the connection
        self.conn.close()
        return answer.status


def cmd_load(args) -> int:
    """fp16 matrix products for `duty` of every `period`; mean nvidia-smi utilisation logged."""
    dev = torch.device("cuda")
    a = torch.randn(2048, 2048, device=dev, dtype=torch.half)
    period, busy = args.period_ms / 1000, args.duty * args.period_ms / 1000
    end = time.perf_counter() + args.seconds
    # nvidia-smi is sampled from its own thread: called inside the loop (the first version,
    # 2026-12-18), a slow call stalled the load and alone it fell to 8-37% for 11 of 30 s
    samples: list[float] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(1.0):
            u = gpu_utilisation()
            if u is not None:
                samples.append(u)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    stop_file = Path(args.stop_file) if args.stop_file else None
    while time.perf_counter() < end and not (stop_file and stop_file.exists()):
        t = time.perf_counter()
        while time.perf_counter() - t < busy:
            for _ in range(4):
                a = (a @ a).clamp_(-1, 1)
            torch.cuda.synchronize()
        rest = period - (time.perf_counter() - t)
        if rest > 0:
            time.sleep(rest)
    stop.set()
    sampler.join(timeout=5)
    report = {"duty": args.duty, "period_ms": args.period_ms, "seconds": args.seconds,
              "utilisation_samples": samples,
              "utilisation_mean": float(np.mean(samples)) if samples else None}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"load done: mean GPU utilisation {report['utilisation_mean']}", flush=True)
    return 0


def cmd_run(args) -> int:
    args.model = args.model or shipped_model(args.content, args.height)
    tables_path, version = MODELS[args.model]
    tables = load_tables(Path(tables_path))
    map_path = ROOT / "configs" / f"hybrid_v2_map_{args.model}_{MAP_BASE.get(args.base, args.base)}.json"
    table = sender.load_map(map_path)
    sources = [Path(p) for p in args.sources] if args.sources else SOURCES
    cfg = live.LiveConfig(sources, args.width, args.height, fps=args.fps,
                          frames=int(round(args.seconds * args.fps)), base=args.base, value=args.value,
                          extra_encoder_args=args.encoder_args.split() if args.encoder_args else [],
                          paced=not args.unpaced)
    src = live.FrameSource(sources, args.width, args.height)
    if args.engine == "wgpu":
        from nvc.hybrid import wgpu_filter as wf
        units = ROOT / "configs" / f"hybrid_correction_{args.model}.json"
        corrects = units.is_file() and not args.levels_only
        gf = wf.GpuFilter(ROOT / "web" / "hybrid" / WEB_MODELS[args.model], args.width, args.height,
                          adapter=wf.pick_adapter(args.adapter), **({"slots": 4, "corrections": True} if corrects else {}))
        engine = {"engine": "wgpu", "adapter": gf.info, "model_sha256": gf.meta["sha256"], "corrections": corrects}
        if corrects:
            sizes = json.loads(units.read_text(encoding="utf-8"))["units"]
            rule = live.CorrectingRule(gf, table, version, sizes, args.fps)
            for _ in range(3):                           # warm-up: pipelines, buffers
                gf.scores_with(src.flat(0), src.flat(1), [3, 4, 5, 6], (0, 1))
                gf.start_sums(0)
                gf.finish_sums()
        else:
            rule = live.GpuLevelRule(gf, table)
            for _ in range(3):
                rule(src.flat(0), src.flat(1), 30.0)
    else:
        fast = fastint.FastInt(tables, args.device)
        rule = live.LevelRule(fast, table, args.device)
        engine = {"engine": "torch", "device": args.device,
                  "fast_path": {"short": fast.short, "wrap": fast.wrap}}
        for _ in range(3):                               # warm-up: kernels, cuBLAS, allocator
            rule(src.planes(0), src.planes(1), 30.0)
    STREAMS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = Path(args.stream) if args.stream else STREAMS / f"{args.name}.264"
    t = time.time()
    if args.audio and not args.live:
        raise SystemExit("--audio goes with --live")
    if args.audio and args.audio != "beeps" and not Path(args.audio).is_file():
        raise SystemExit(f"no audio file {args.audio}")
    tee = (LiveOut(args.live, args.fps, args.audio, cfg.frames / args.fps, cfg.paced)
           if args.live else None)
    result = live.run(cfg, rule, version, out, tee=tee, on_start=tee.start if tee is not None else None)
    sound = None
    if tee is not None:
        status = tee.close()
        print(f"live: {tee.sent} bytes of MPEG-TS to {args.live} (relay answered {status})", flush=True)
        if args.audio:
            sound = {"source": args.audio, "codec": "aac 128 kbit/s, 48 kHz stereo", "samples": tee.audio_samples,
                     "block_late_max_s": tee.audio_late_s,
                     "error": None if tee.audio_error is None else repr(tee.audio_error)}
            print(f"sound: {sound}", flush=True)
    report = Path(args.report) if args.report else RESULTS / f"{args.name}.json"
    extra = {"gate": "H6", "name": args.name, "model": args.model, "tables": str(tables_path),
             "map": str(map_path.relative_to(ROOT)), "version": version, **engine,
             "sources": [str(p) for p in sources], "stream": str(out), "started": t, "sound": sound,
             "player_check": None}
    live.write_report(report, result, extra)          # the timings first: a failing check keeps them
    check = live.check_stream(out.read_bytes(), args.width, args.height)
    levels_ok = (check["levels"] == [r["level"] for r in result["records"]] and not check["unknown_corrections"]
                 and check["corrections"] == [r.get("correction") for r in result["records"]])
    extra["player_check"] = {k: v for k, v in check.items() if k not in ("levels", "corrections")} | {"levels_match": levels_ok}
    live.write_report(report, result, extra)
    s = result["summary"]
    print(f"{args.name}: {s['frames']} frames, {s['throughput_fps']:.1f} frames/s, latency median "
          f"{s['latency_median_s']:.3f} s, max {s['latency_max_s']:.3f} s, rule {s['rule_ms_median']:.1f} ms "
          f"median; player check: {check['decoded_frames']} frames, {check['crc_mismatches']} CRC "
          f"mismatches, levels match {levels_ok}", flush=True)
    return 0


LOAD_ALONE = (40.0, 60.0)


def judge(report: dict, load: dict | None, alone: dict | None, frames: int = 9000, model: str = "pilot") -> dict:
    s, pc = report["summary"], report["player_check"]
    lat = [r["latency"] for r in report["records"]]
    valid = (report.get("model") == model and report["summary"]["paced"] and bool(report.get("corrections")) == (model != "pilot")
             and pc["decoded_frames"] == s["frames"] and pc["crc_mismatches"] == 0 and pc["levels_match"]
             and load is not None and load.get("utilisation_mean") is not None
             and alone is not None and alone.get("utilisation_mean") is not None
             and LOAD_ALONE[0] <= alone["utilisation_mean"] <= LOAD_ALONE[1])
    passed = valid and s["frames"] == frames and max(lat) < LATENCY_BAR_S
    return {"bar": f"all {frames} frames (5 min at 30 frames/s) sent and every frame out within "
                   f"{LATENCY_BAR_S} s of its capture slot (so no backlog builds: 30 frames/s "
                   "sustained), with the fixed load on the GPU",
            "valid": valid, "passed": passed, "frames": s["frames"],
            "latency_max_s": max(lat), "latency_p99_s": s["latency_p99_s"],
            "latency_median_s": s["latency_median_s"], "min_window_fps": s["min_window_fps"],
            "throughput_fps": s["throughput_fps"], "rule_ms_median": s["rule_ms_median"],
            "rule_ms_p99": s["rule_ms_p99"], "kbit_per_s": s["kbit_per_s"],
            "side_messages": s["side_messages"], "side_bytes": s["side_bytes"],
            "player_check": pc, "load_utilisation_mean": None if load is None else load.get("utilisation_mean"),
            "load_alone_utilisation_mean": None if alone is None else alone.get("utilisation_mean")}


def cmd_verdict(args) -> int:
    report = json.loads((RESULTS / f"{args.name}.json").read_text(encoding="utf-8"))
    lp = RESULTS / f"{args.name}_load.json"
    load = json.loads(lp.read_text(encoding="utf-8")) if lp.is_file() else None
    la = RESULTS / f"{args.name}_load_alone.json"
    alone = json.loads(la.read_text(encoding="utf-8")) if la.is_file() else None
    v = judge(report, load, alone, model=args.model)
    unpaced = RESULTS / f"{args.name}_unpaced.json"
    if unpaced.is_file():
        v["unpaced_throughput_fps"] = json.loads(unpaced.read_text(encoding="utf-8"))["summary"]["throughput_fps"]
    (RESULTS / f"{args.name}_verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    state = "PASSED" if v["passed"] else ("FAILED" if v["valid"] else "NOT VALID")
    what = "GATE H6 (live sender)" if args.model == "pilot" else "STEP 2b, THE LIVE SENDER"
    text = (f"{what}, run {args.name}: {state}\n"
            f"  {v['frames']} frames; latency median {v['latency_median_s']:.3f} s, p99 {v['latency_p99_s']:.3f} s, "
            f"max {v['latency_max_s']:.3f} s (bar < {LATENCY_BAR_S} s); min 10 s window {v['min_window_fps']} frames/s\n"
            f"  level rule {v['rule_ms_median']:.1f} ms median, {v['rule_ms_p99']:.1f} ms p99; "
            f"{v['kbit_per_s']:.0f} kbit/s, {v['side_messages']} SEI messages ({v['side_bytes']} B)\n"
            f"  fixed load: {v['load_alone_utilisation_mean']}% GPU use alone (40-60% required), "
            f"{v['load_utilisation_mean']}% during the run; unpaced throughput "
            f"{v.get('unpaced_throughput_fps')}\n"
            f"  player check: {v['player_check']}\n")
    (RESULTS / f"{args.name}_verdict.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def cmd_mux(args) -> int:
    """A sent stream (raw H.264, side messages in it) into MPEG-TS, or into MP4 with its index in
    front if the output's name ends in .mp4 (R19): the video copied as it is, timestamps generated at the frame rate, optional audio (`beeps`: 1 kHz for 50 ms at every
    whole second, the stream's length; or an audio file) as AAC. With B-frames the times come from the
    pictures' display order. Checks that every side message survives the round trip."""
    from nvc.hybrid import h264, sei
    video = Path(args.video).read_bytes()
    sp = sei.AccessUnitSplitter()
    aus = sp.feed(video) + sp.flush()
    seconds = len(aus) / args.fps
    ffmpeg = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    # the picture first: muxed straight from raw H.264, ffmpeg wrote the sound behind all of it
    alone = args.out.with_suffix(".video.ts")
    pics, times = h264.parse_stream(video), []
    if any(p.slice_type == "B" for p in pics):             # raw H.264 has no times: number them in display order
        late = max(p.decode_index - i for i, p in enumerate(pics))
        shown = "+".join(f"{i + late}*eq(N,{p.decode_index})" for i, p in enumerate(pics))
        times = ["-bsf:v", f"setts=dts='N/{args.fps:g}/TB':pts='({shown})/{args.fps:g}/TB'"]
    subprocess.run([*ffmpeg, "-fflags", "+genpts", "-r", f"{args.fps:g}", "-f", "h264", "-i", str(args.video),
                    "-c:v", "copy", *times, "-f", "mpegts", str(alone)], check=True)
    cmd = [*ffmpeg, "-i", str(alone)]
    audio = bool(args.audio)
    if args.audio == "beeps":
        cmd += ["-f", "lavfi", "-i", beeps(seconds)]
    elif args.audio:
        cmd += ["-i", str(args.audio)]
    cmd += ["-map", "0:v", "-c:v", "copy"]
    if audio:
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "96k"]
    cmd += [*(["-f", "mp4", "-movflags", "+faststart"] if args.out.suffix.lower() == ".mp4" else ["-f", "mpegts"]), str(args.out)]
    subprocess.run(cmd, check=True)
    alone.unlink()
    back = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(args.out), "-map", "0:v",
                           "-c", "copy", "-f", "h264", "-"], capture_output=True, check=True).stdout
    sp2 = sei.AccessUnitSplitter()
    back_aus = sp2.feed(back) + sp2.flush()
    same = [sei.read_side(a) for a in aus] == [sei.read_side(b) for b in back_aus]
    print(f"muxed {len(aus)} frames ({seconds:.2f} s){' with audio' if audio else ''} into {args.out}; "
          f"side messages identical after demuxing: {same}", flush=True)
    return 0 if same and len(back_aus) == len(aus) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("load")
    p.add_argument("--seconds", type=float, default=400)
    p.add_argument("--duty", type=float, default=0.5)
    p.add_argument("--period-ms", type=float, default=100)
    p.add_argument("--out", type=Path)
    p.add_argument("--stop-file", type=Path, help="stop early once this file exists")
    p.set_defaults(func=cmd_load)
    p = sub.add_parser("run")
    p.add_argument("--name", default="h6")
    p.add_argument("--content", choices=list(SHIPPED), default="camera",
                   help="the source type: picks the shipped filter")
    p.add_argument("--model", choices=list(MODELS), help="this filter instead of the shipped one")
    p.add_argument("--base", default="nvenc_cbr")
    p.add_argument("--value", type=int, default=6000, help="kbit/s for CBR")
    p.add_argument("--seconds", type=float, default=300)
    p.add_argument("--fps", type=float, default=FPS)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--sources", nargs="*")
    p.add_argument("--stream")
    p.add_argument("--report", help="report path (default outputs/p20_hybrid_phase3/<name>.json)")
    p.add_argument("--unpaced", action="store_true")
    p.add_argument("--encoder-args", help="extra encoder arguments, e.g. '-x264-params rc-lookahead=0:sync-lookahead=0'")
    p.add_argument("--live", help="also stream MPEG-TS to this relay URL (POST), e.g. http://127.0.0.1:8765/live/h6")
    p.add_argument("--audio", help="with --live: sound to stream with the picture, 'beeps' or an audio file (looped)")
    p.add_argument("--engine", choices=["wgpu", "torch"], default="wgpu",
                   help="wgpu: the player's WebGPU kernels (default); torch: fastint")
    p.add_argument("--adapter", choices=["discrete", "integrated"], default="discrete")
    p.add_argument("--device", default="cuda", help="torch engine only")
    p.add_argument("--levels-only", action="store_true", help="no corrections: the messages of before step 2b")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("mux")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=FPS)
    p.add_argument("--audio", help="'beeps' or an audio file")
    p.set_defaults(func=cmd_mux)
    p = sub.add_parser("verdict")
    p.add_argument("--name", default="h6")
    p.add_argument("--model", choices=list(MODELS), default="pilot", help="the filter the run must have used")
    p.set_defaults(func=cmd_verdict)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
