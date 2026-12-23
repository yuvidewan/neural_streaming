"""Gate H6, the live sender (docs/PLAN_hybrid.md): 1080p30 from a file through NVENC, the level
choice and SEI insertion, for 5 minutes, while a fixed load uses about half of the GPU. Bar:
30 frames/s or more sustained, under 2 s from frame in to stream out.

    python scripts/hybrid_live.py load --seconds 400        # the fixed GPU load (own process)
    python scripts/hybrid_live.py run --name h6 [--unpaced --seconds 60]
    python scripts/hybrid_live.py verdict

`run` sends the four 1080p camera development videos, played back to back in a loop at
30 frames/s, through `nvc.hybrid.live` with the filter shipped for that content (`--content`,
decision of 2026-12-23: SHIPPED below; 720 lines or less use light v2) or the one named with
`--model`, and its NVENC QP-to-level map, writes the stream to C:/hybrid_scratch/h6 and a
report (every frame's timing, level and size, and what a player sees: decoded frames, SEI
messages, CRC checks) to outputs/p20_hybrid_phase3/<name>.json (h6, h6_unpaced; the load's
measurement in h6_load.json).

`load` keeps the GPU busy about half the time: fp16 matrix products for 50 ms of every 100 ms.
It samples nvidia-smi once a second and writes the mean utilisation it measured. It is measured
alone first for 30 s (h6_load_alone.json: it must read 40-60%), then runs through the sender's
run (h6_load.json, which then includes the sender's own GPU work).

Gate H6 was run with the shipped pilot of that day: to repeat it, add `--model pilot`.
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
from nvc.hybrid import fastint, live, sender  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "p20_hybrid_phase3"
STREAMS = Path("C:/hybrid_scratch/h6")
SOURCES = [Path(f"C:/pilot_scratch/dev/{v}_1920x1080_50fps_96f.yuv")
           for v in ("CityAlley", "FlowerKids", "RaceNight", "SunBath")]
# filter -> (its integer tables, its version in the side message: web/hybrid/models.json)
MODELS = {"pilot_fix": ("C:/hybrid_scratch/h2_fix/int_tables.npz", 9),
          "full_fix": ("C:/hybrid_scratch/v2_full_fix/int_tables.npz", 8),
          "light": ("C:/hybrid_scratch/v2_light/int_tables.npz", 2),
          "pilot": ("C:/hybrid_scratch/h2_int/int_tables.npz", 6),        # shipped until 2026-12-23
          "full": ("C:/hybrid_scratch/v2_full/int_tables.npz", 1)}        # shipped until 2026-12-23
WEB_MODELS = {"pilot_fix": "model_pilot_fix", "full_fix": "model_full_fix", "light": "model_light",
              "pilot": "model", "full": "model_full"}                     # the player's files
# the filters shipped above 720 lines, by the source type the streaming app knows (decision of
# 2026-12-23: pilot_fix for the pilot, full_fix for full v2); 720 lines or less: light v2
SHIPPED = {"camera": "pilot_fix", "screen": "full_fix", "animation": "full_fix"}
MAP_BASE = {"nvenc_cbr": "nvenc_lowlatency", "nvenc_lowlatency": "nvenc_lowlatency"}
LATENCY_BAR_S = 2.0
FPS = 30.0


def shipped_model(content: str, height: int) -> str:
    return "light" if height <= 720 else SHIPPED[content]


def gpu_utilisation() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


class LiveOut:
    """The sent access units, muxed into MPEG-TS as they come (ffmpeg, video copied, PTS = frame
    index x 90000 / fps, no mux delay) and streamed to the relay (POST <url>, chunked)."""

    def __init__(self, url: str, fps: float) -> None:
        import http.client
        from urllib.parse import urlparse
        u = urlparse(url)
        self.conn = http.client.HTTPConnection(u.hostname, u.port or 80)
        self.conn.putrequest("POST", u.path)
        self.conn.putheader("Transfer-Encoding", "chunked")
        self.conn.putheader("Content-Type", "video/mp2t")
        self.conn.endheaders()
        self.mux = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-fflags", "+genpts",
                                     "-probesize", "32", "-analyzeduration", "0", "-r", f"{fps:g}", "-f", "h264",
                                     "-i", "pipe:0", "-c:v", "copy", "-muxdelay", "0", "-muxpreload", "0",
                                     "-flush_packets", "1", "-f", "mpegts", "pipe:1"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.sent = 0
        self.pusher = threading.Thread(target=self._push, daemon=True)
        self.pusher.start()

    def _push(self) -> None:
        while True:
            b = self.mux.stdout.read1(1 << 16)
            if not b:
                break
            self.conn.send(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            self.sent += len(b)
        self.conn.send(b"0\r\n\r\n")

    def __call__(self, au: bytes) -> None:
        self.mux.stdin.write(au)
        self.mux.stdin.flush()

    def close(self) -> int:
        self.mux.stdin.close()
        self.mux.wait()
        self.pusher.join(timeout=30)
        status = self.conn.getresponse().status
        self.conn.close()
        return status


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
        gf = wf.GpuFilter(ROOT / "web" / "hybrid" / WEB_MODELS[args.model], args.width, args.height,
                          adapter=wf.pick_adapter(args.adapter))
        rule = live.GpuLevelRule(gf, table)
        engine = {"engine": "wgpu", "adapter": gf.info, "model_sha256": gf.meta["sha256"]}
        for _ in range(3):                               # warm-up: pipelines, buffers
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
    tee = LiveOut(args.live, args.fps) if args.live else None
    result = live.run(cfg, rule, version, out, tee=tee)
    if tee is not None:
        print(f"live: {tee.sent} bytes of MPEG-TS to {args.live} (relay answered {tee.close()})", flush=True)
    report = Path(args.report) if args.report else RESULTS / f"{args.name}.json"
    extra = {"gate": "H6", "name": args.name, "model": args.model, "tables": str(tables_path),
             "map": str(map_path.relative_to(ROOT)), "version": version, **engine,
             "sources": [str(p) for p in sources], "stream": str(out), "started": t,
             "player_check": None}
    live.write_report(report, result, extra)          # the timings first: a failing check keeps them
    check = live.check_stream(out.read_bytes(), args.width, args.height)
    levels_ok = check["levels"] == [r["level"] for r in result["records"]]
    extra["player_check"] = {k: v for k, v in check.items() if k != "levels"} | {"levels_match": levels_ok}
    live.write_report(report, result, extra)
    s = result["summary"]
    print(f"{args.name}: {s['frames']} frames, {s['throughput_fps']:.1f} frames/s, latency median "
          f"{s['latency_median_s']:.3f} s, max {s['latency_max_s']:.3f} s, rule {s['rule_ms_median']:.1f} ms "
          f"median; player check: {check['decoded_frames']} frames, {check['crc_mismatches']} CRC "
          f"mismatches, levels match {levels_ok}", flush=True)
    return 0


LOAD_ALONE = (40.0, 60.0)


def judge(report: dict, load: dict | None, alone: dict | None, frames: int = 9000) -> dict:
    s, pc = report["summary"], report["player_check"]
    lat = [r["latency"] for r in report["records"]]
    valid = (report.get("model") == "pilot" and report["summary"]["paced"]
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
    v = judge(report, load, alone)
    unpaced = RESULTS / f"{args.name}_unpaced.json"
    if unpaced.is_file():
        v["unpaced_throughput_fps"] = json.loads(unpaced.read_text(encoding="utf-8"))["summary"]["throughput_fps"]
    (RESULTS / f"{args.name}_verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    state = "PASSED" if v["passed"] else ("FAILED" if v["valid"] else "NOT VALID")
    text = (f"GATE H6 (live sender), run {args.name}: {state}\n"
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
    """A sent stream (raw H.264, side messages in it) into MPEG-TS (R19): the video copied as it
    is, timestamps generated at the frame rate, optional audio (`beeps`: 1 kHz for 50 ms at every
    whole second, the stream's length; or an audio file) as AAC. Checks that every side message
    survives the round trip."""
    from nvc.hybrid import sei
    video = Path(args.video).read_bytes()
    sp = sei.AccessUnitSplitter()
    aus = sp.feed(video) + sp.flush()
    seconds = len(aus) / args.fps
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-fflags", "+genpts", "-r", f"{args.fps:g}",
           "-f", "h264", "-i", str(args.video)]
    audio = bool(args.audio)
    if args.audio == "beeps":
        cmd += ["-f", "lavfi", "-i", f"aevalsrc=0.3*sin(2*PI*1000*t)*lt(mod(t\\,1)\\,0.05):s=48000:d={seconds:.6f}"]
    elif args.audio:
        cmd += ["-i", str(args.audio)]
    cmd += ["-map", "0:v", "-c:v", "copy"]
    if audio:
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-f", "mpegts", str(args.out)]
    subprocess.run(cmd, check=True)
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
    p.add_argument("--engine", choices=["wgpu", "torch"], default="wgpu",
                   help="wgpu: the player's WebGPU kernels (default); torch: fastint")
    p.add_argument("--adapter", choices=["discrete", "integrated"], default="discrete")
    p.add_argument("--device", default="cuda", help="torch engine only")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("mux")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=FPS)
    p.add_argument("--audio", help="'beeps' or an audio file")
    p.set_defaults(func=cmd_mux)
    p = sub.add_parser("verdict")
    p.add_argument("--name", default="h6")
    p.set_defaults(func=cmd_verdict)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
