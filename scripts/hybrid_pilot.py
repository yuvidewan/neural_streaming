"""The H.264 + learned post-filter pilot (docs/PLAN_hybrid_pilot.md).

    hybrid_pilot.py macs [--out J]
        Receiver MAC per luma pixel at 1920x1080 for the configured filter (the budget test).
    hybrid_pilot.py bench [--batch N]
        Training steps per second on random data (to size the schedule, before any data).
    hybrid_pilot.py pairs-davis --pairs DIR
        Our DAVIS train split at its original 480p, each sequence at 3 random CRFs (18..46).
    hybrid_pilot.py pairs-vimeo --chunk K --pairs DIR [--scratch-dir D]
        One Vimeo-90K chunk (downloaded from Kaggle if absent), one random CRF per septuplet.
        The chunk is deleted once its pairs are written.
    hybrid_pilot.py train --pairs DIR --out DIR
        The schedule in configs/hybrid_pilot.json, at most 24 GPU hours. Resumes from
        DIR/latest.pt; a HOLD file next to DIR pauses it before it starts.
    hybrid_pilot.py eval --checkpoint C --manifest M --anchors S.json --streams D --out R.json
        The development set: each x264 low-delay stream at CRF 20..44 is decoded, the sender
        picks a level (or off) per frame against the source, and the result is scored in YUV.
        Rate = stream bytes + 4 bits per frame.
    hybrid_pilot.py verdict --checkpoint C --anchors S.json --results R.json --out V.json
        The plan's fixed verdict against plain x264 low-delay.
    hybrid_pilot.py speed --checkpoint C [--out J]
        Filter frames per second at 1080p on the GPU (fp16): one level (receiver) and all 15
        (sender).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from nvc.evaluation import fair  # noqa: E402
from nvc.hybrid import pairs as hp  # noqa: E402
from nvc.hybrid.filter import (CONFIG_PATH, CRF_RANGE, LEVELS, OFF, SIDE_BITS,  # noqa: E402
                               PostFilter, choose_frame, load_config, macs_per_pixel,
                               to_uint8)

REPO = Path(__file__).resolve().parents[1]
EVAL_CRFS = tuple(range(20, 45, 2))          # fixed by the plan: CRF 20..44, 13 points
BASE_ARM = "x264_lowdelay"
CAP_HOURS = 24.0
BUDGET = 10_000
DAVIS_CRFS = 3
DAVIS_FPS = 24.0
VIMEO_FPS = 30.0


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)


def on_charger() -> bool:
    """True when the laptop runs on mains power (Windows GetSystemPowerStatus; True elsewhere
    or if unknown)."""
    if sys.platform != "win32":
        return True
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    status = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return True
    return status.ACLineStatus != 0          # 0 = battery, 1 = mains, 255 = unknown


def wait_for_charger(before_wait=None) -> bool:
    """The user's rule: GPU jobs run only on the charger. On battery, call `before_wait` (e.g.
    save a checkpoint) once, then wait until mains power is back. Returns True if it waited."""
    if on_charger():
        return False
    print(f"[power] on battery at {time.strftime('%H:%M')}: paused until the charger is back",
          flush=True)
    if before_wait is not None:
        before_wait()
    while not on_charger():
        time.sleep(30)
    print(f"[power] charger back at {time.strftime('%H:%M')}: resuming", flush=True)
    return True


def load_schedule(path: Path = CONFIG_PATH) -> dict[str, Any]:
    schedule = json.loads(Path(path).read_text(encoding="utf-8"))["train"]
    if schedule["hours"] > CAP_HOURS:
        raise SystemExit(f"schedule asks for {schedule['hours']} GPU hours; the cap is {CAP_HOURS}")
    return schedule


# --------------------------------------------------------------------------------------------
# macs, bench
# --------------------------------------------------------------------------------------------


def cmd_macs(args) -> int:
    model = PostFilter(load_config()).eval()
    out = {"config": model.config, "parameters": sum(p.numel() for p in model.parameters()),
           "receiver_macs_per_pixel": macs_per_pixel(model),
           "sender_macs_per_pixel": macs_per_pixel(model) * LEVELS}
    print(json.dumps(out, indent=1))
    if args.out:
        write_json(args.out, out)
    return 0


def split_batch(luma: torch.Tensor, chroma: torch.Tensor):
    """uint8 batches -> float source and decoded planes in [0, 1]."""
    luma = luma.float().div_(255.0)
    chroma = chroma.float().div_(255.0)
    src = (luma[:, 0:1], chroma[:, 0:1], chroma[:, 1:2])
    dec = (luma[:, 1:2], chroma[:, 2:3], chroma[:, 3:4])
    return src, dec


def weighted_mse(a, b) -> torch.Tensor:
    """(6 MSE_Y + MSE_U + MSE_V) / 8 per sample, the score's weights."""
    m = [((x.float() - y.float()) ** 2).mean((1, 2, 3)) for x, y in zip(a, b)]
    return (6.0 * m[0] + m[1] + m[2]) / 8.0


def training_step(model, optimizer, luma, chroma, level) -> dict[str, float]:
    src, dec = split_batch(luma, chroma)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(*dec, level)
    loss_each = weighted_mse(out, src)
    loss = loss_each.mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    with torch.no_grad():
        base = weighted_mse(dec, src).clamp_min(1e-12)
        gain = 10.0 * torch.log10(base / loss_each.detach().clamp_min(1e-12))
    return {"loss": float(loss.detach()), "gain_db": float(gain.mean())}


def cmd_bench(args) -> int:
    device = torch.device("cuda")
    model = PostFilter(load_config()).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    c = args.crop
    luma = torch.randint(0, 256, (args.batch, 2, c, c), dtype=torch.uint8, device=device)
    chroma = torch.randint(0, 256, (args.batch, 4, c // 2, c // 2), dtype=torch.uint8,
                           device=device)
    level = torch.randint(0, LEVELS, (args.batch,), device=device)
    for _ in range(10):
        training_step(model, optimizer, luma, chroma, level)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for _ in range(args.steps):
        training_step(model, optimizer, luma, chroma, level)
    torch.cuda.synchronize()
    rate = args.steps / (time.perf_counter() - started)
    print(f"batch {args.batch}, crop {c}: {rate:.2f} steps/s, {rate * 3600:.0f} steps/h, "
          f"{rate * args.batch:.0f} crops/s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return 0


# --------------------------------------------------------------------------------------------
# pairs
# --------------------------------------------------------------------------------------------


def davis_train_names() -> list[str]:
    """Sequence names of our own DAVIS train split, checked disjoint from val and test."""
    def names(split):
        return {p.name.rsplit("_", 1)[0] for p in (REPO / "data" / "frames" / split).glob("*.png")}
    train, val, test = names("train"), names("val"), names("test")
    if not train or train & (val | test):
        raise SystemExit(f"DAVIS split problem: {len(train)} train, overlap {train & (val | test)}")
    return sorted(train)


def davis_sequence(name: str) -> tuple[np.ndarray, int, int]:
    """One DAVIS 480p JPEG sequence -> flat 4:2:0 BT.709 limited range (via RGB)."""
    import cv2
    folder = REPO / "data" / "external" / "DAVIS" / "JPEGImages" / "480p" / name
    files = sorted(folder.glob("*.jpg"))
    if not files:
        raise FileNotFoundError(folder)
    first = cv2.imread(str(files[0]))
    h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
    rgb = np.stack([cv2.imread(str(f))[:h, :w, ::-1] for f in files])
    return fair.rgb_to_yuv420(np.ascontiguousarray(rgb)), w, h


def cmd_pairs_davis(args) -> int:
    root = Path(args.pairs)
    if hp.is_complete(root, "davis"):
        print("davis pairs already complete")
        return 0
    names = davis_train_names()
    rng = random.Random(1234)
    plan = [(n, sorted(rng.sample(range(CRF_RANGE[0], CRF_RANGE[1] + 1), DAVIS_CRFS)))
            for n in names]

    def work(item):
        name, crfs = item
        source, w, h = davis_sequence(name)
        decoded = [hp.encode_decode(source, w, h, crf, DAVIS_FPS)[0] for crf in crfs]
        return name, source, decoded, w, h, crfs

    writer = hp.PairWriter(root, "davis", {"fps": DAVIS_FPS, "arm": BASE_ARM})
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (name, source, decoded, w, h, crfs) in enumerate(pool.map(work, plan)):
            writer.add(source, decoded, w, h, crfs, {"clip": name})
            print(f"[davis {i + 1}/{len(plan)}] {name} {w}x{h} crfs {crfs}", flush=True)
    writer.close()
    print(f"davis pairs: {len(plan)} sequences, {writer.offset / 2**30:.2f} GiB")
    return 0


def vimeo_clip(directory: Path) -> tuple[np.ndarray, int, int]:
    import cv2
    rgb = np.stack([cv2.imread(str(directory / f"im{i}.png"))[:, :, ::-1] for i in range(1, 8)])
    h, w = rgb.shape[1] // 2 * 2, rgb.shape[2] // 2 * 2
    return fair.rgb_to_yuv420(np.ascontiguousarray(rgb[:, :h, :w])), w, h


def cmd_pairs_vimeo(args) -> int:
    import p1_pframe as p1
    root = Path(args.pairs)
    name = f"vimeo{args.chunk}"
    scratch = Path(args.scratch_dir) / f"chunk_{args.chunk}"
    if hp.is_complete(root, name):
        print(f"{name} pairs already complete")
        if scratch.is_dir():
            shutil.rmtree(scratch, ignore_errors=True)
        return 0
    group_root = next((p.parent.parent.parent for p in scratch.rglob("im1.png")), None) \
        if scratch.is_dir() else None
    if group_root is None:
        chunks_mod = p1._load_script("train_vimeo_qat_combined")
        group_root = chunks_mod.download_and_extract_chunk(
            args.chunk, scratch, dataset_owner=chunks_mod.KAGGLE_DATASET_OWNER,
            dataset_prefix=chunks_mod.KAGGLE_DATASET_PREFIX)
    clips = p1.complete_clip_dirs(group_root)
    rng = random.Random(args.chunk)
    plan = [(d, rng.randint(*CRF_RANGE)) for d in clips]

    def work(item):
        directory, crf = item
        source, w, h = vimeo_clip(directory)
        return directory, source, hp.encode_decode(source, w, h, crf, VIMEO_FPS)[0], w, h, crf

    writer = hp.PairWriter(root, name, {"fps": VIMEO_FPS, "arm": BASE_ARM, "chunk": args.chunk})
    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (directory, source, decoded, w, h, crf) in enumerate(pool.map(work, plan)):
            writer.add(source, [decoded], w, h, [crf],
                       {"clip": f"{directory.parent.name}/{directory.name}"})
            if (i + 1) % 500 == 0 or i + 1 == len(plan):
                print(f"[{name} {i + 1}/{len(plan)}] {time.time() - started:.0f} s", flush=True)
    writer.close()
    print(f"{name} pairs: {len(plan)} clips, {writer.offset / 2**30:.2f} GiB; deleting {scratch}")
    shutil.rmtree(scratch, ignore_errors=True)
    return 0


# --------------------------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------------------------


VALIDATION_CROPS = 1024


def validation_crops(root: Path, names: list[str], crop: int):
    """A fixed set of crops from the held-out clips (same seed every run and every resume):
    uint8 luma [K, 2, c, c], chroma [K, 4, c/2, c/2], levels [K]."""
    held = hp.PairDataset(root, names, crop, holdout="only")
    state = random.getstate()
    random.seed(20261209)
    picks = random.sample(range(len(held)), min(VALIDATION_CROPS, len(held)))
    items = [held[i] for i in picks]
    random.setstate(state)
    return (torch.stack([i[0] for i in items]), torch.stack([i[1] for i in items]),
            torch.tensor([i[2] for i in items]))


@torch.no_grad()
def validation_gain(model: PostFilter, val, device, batch: int = 64) -> float:
    """Mean PSNR gain (dB, the score's 6:1:1 weights) over the held-out crops, with the output
    rounded to 8 bits as the receiver shows it. fp32."""
    was_training = model.training
    model.eval()
    gains = []
    for i in range(0, len(val[2]), batch):
        src, dec = split_batch(val[0][i:i + batch].to(device), val[1][i:i + batch].to(device))
        out = model(*dec, val[2][i:i + batch].to(device))
        out = tuple(to_uint8(o).float().div_(255.0) for o in out)
        base = weighted_mse(dec, src).clamp_min(1e-12)
        gains.append(10.0 * torch.log10(base / weighted_mse(out, src).clamp_min(1e-12)))
    model.train(was_training)
    return float(torch.cat(gains).mean())


def cmd_train(args) -> int:
    out = Path(args.out)
    hold = out.parent / "HOLD"
    if hold.is_file():
        print(f"training held: {hold} exists (delete it and rerun the chain to start)", flush=True)
        return 3
    full = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    schedule = load_schedule()
    device = torch.device("cuda")
    torch.manual_seed(schedule["seed"])
    random.seed(schedule["seed"])
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    model = PostFilter(load_config()).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=schedule["lr"])
    state = {"seconds": 0.0, "step": 0, "history": []}
    if latest.is_file():
        saved = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        print(f"[resume] {state['seconds'] / 3600:.2f} h, step {state['step']}", flush=True)
    sets = args.sets or full["data"]["sets"]      # --sets and --max-steps: smoke tests only
    dataset = hp.PairDataset(args.pairs, sets, schedule["crop"], holdout="exclude")
    val = validation_crops(args.pairs, sets, schedule["crop"])
    random.seed(schedule["seed"] + state["step"])
    write_json(out / "schedule_used.json", {"config": full, "pair_frames": len(dataset),
                                            "validation_crops": len(val[2])})
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=schedule["batch"], shuffle=True, num_workers=args.num_workers,
        drop_last=True, persistent_workers=args.num_workers > 0, pin_memory=True)
    budget = schedule["hours"] * 3600
    print(f"[train] {len(dataset)} frame versions, batch {schedule['batch']}, "
          f"{schedule['hours']} h", flush=True)

    def checkpoint() -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "state": state, "config": model.config}, out / "latest.tmp")
        for _ in range(30):     # OneDrive or antivirus can briefly lock the file
            try:
                (out / "latest.tmp").replace(latest)
                return
            except PermissionError:
                time.sleep(2)
        raise RuntimeError("could not replace latest.pt")

    state.setdefault("best_val", -math.inf)
    state.setdefault("best_step", 0)
    state.setdefault("validation", [])

    def validate() -> None:
        """Held-out gain; the best checkpoint so far is kept as best.pt (amendment 1)."""
        gain = validation_gain(model, val, device)
        recent = [h["gain_db"] for h in state["history"][-5:]]
        train_gain = float(np.mean(recent)) if recent else float("nan")
        state["validation"].append({"step": state["step"], "hours": state["seconds"] / 3600,
                                    "val_gain_db": gain, "train_gain_db": train_gain})
        improved = gain > state["best_val"]
        if improved:
            state["best_val"], state["best_step"] = gain, state["step"]
            torch.save({"model": model.state_dict(), "config": model.config,
                        "step": state["step"], "val_gain_db": gain}, out / "best.pt")
        print(f"  [held-out] step {state['step']}: {gain:+.4f} dB (training {train_gain:+.4f} dB)"
              f"{'  new best' if improved else ''}", flush=True)

    last_save, tick, window = time.time(), time.time(), {}
    while state["seconds"] < budget:
        for luma, chroma, level in loader:
            decay = state["seconds"] >= schedule["decay_after_hours"] * 3600
            lr = schedule["lr"] * (schedule["lr_final_factor"] if decay else 1.0)
            for group in optimizer.param_groups:
                group["lr"] = lr
            stats = training_step(model, optimizer, luma.to(device, non_blocking=True),
                                  chroma.to(device, non_blocking=True),
                                  level.to(device, non_blocking=True))
            if not math.isfinite(stats["loss"]):
                raise RuntimeError(f"non-finite loss at step {state['step']}")
            now = time.time()
            state["seconds"] += now - tick
            tick = now
            state["step"] += 1
            for k, v in stats.items():
                window[k] = window.get(k, 0.0) + v
            window["n"] = window.get("n", 0) + 1
            if state["step"] % args.log_every == 0:
                entry = {k: window[k] / window["n"] for k in stats}
                entry.update(step=state["step"], lr=lr, hours=state["seconds"] / 3600)
                state["history"].append(entry)
                print(f"  step {state['step']:8d}  loss {entry['loss']:.3e}  gain "
                      f"{entry['gain_db']:+.3f} dB  {entry['hours']:.2f} h", flush=True)
                window = {}
            if state["step"] % 200 == 0 and wait_for_charger(checkpoint):
                last_save = tick = time.time()      # paused time is not training time
            if now - last_save > schedule["checkpoint_minutes"] * 60:
                validate()
                checkpoint()
                last_save = tick = time.time()      # saving time is not training time
            if state["seconds"] >= budget or (args.max_steps and state["step"] >= args.max_steps):
                break
        if args.max_steps and state["step"] >= args.max_steps:
            break
    validate()
    checkpoint()
    torch.save({"model": model.state_dict(), "config": model.config, "step": state["step"]},
               out / "model.pt")
    print(f"training complete: {state['step']} steps; best held-out gain "
          f"{state['best_val']:+.4f} dB at step {state['best_step']} (best.pt)", flush=True)
    return 0


# --------------------------------------------------------------------------------------------
# eval, verdict, speed
# --------------------------------------------------------------------------------------------


def load_model(path: Path, device) -> PostFilter:
    saved = torch.load(path, map_location=device, weights_only=False)
    model = PostFilter(saved["config"]).to(device).eval()
    model.load_state_dict(saved["model"])
    return model


def filter_video(model: PostFilter, source: np.ndarray, decoded: np.ndarray, width: int,
                 height: int, device) -> tuple[np.ndarray, list[int]]:
    """The sender's per-frame choice over a whole decoded video. Returns (output flat 4:2:0,
    the choice per frame: 0..14, or OFF)."""
    src_planes = fair.split_planes(source, width, height)
    dec_planes = fair.split_planes(decoded, width, height)
    out = [p.copy() for p in dec_planes]
    choices = []
    for f in range(src_planes[0].shape[0]):
        s = tuple(torch.from_numpy(np.ascontiguousarray(p[f])).to(device)[None, None]
                  for p in src_planes)
        d = tuple(torch.from_numpy(np.ascontiguousarray(p[f])).to(device)[None, None]
                  for p in dec_planes)
        choice, planes, _ = choose_frame(model, s, d)
        choices.append(choice)
        if choice != OFF:
            for o, p in zip(out, planes):
                o[f] = p[0, 0].cpu().numpy()
    n = out[0].shape[0]
    flat = np.concatenate([p.reshape(n, -1) for p in out], axis=1).ravel()
    return flat, choices


def cmd_eval(args) -> int:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    model = load_model(args.checkpoint, device)
    videos = fair.load_manifest(args.manifest)
    anchors = json.loads(Path(args.anchors).read_text(encoding="utf-8"))["points"]
    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {
        "codec": f"x264 {BASE_ARM} + post-filter ({args.checkpoint})",
        "rate": f"stream bytes + {SIDE_BITS} bits per frame", "points": {}}
    for video in videos:
        source = fair.read_yuv(video)
        done = {p["crf"] for p in results["points"].get(video.name, [])}
        base_points = {p["crf"]: p for p in anchors[video.name][BASE_ARM]}
        for crf in EVAL_CRFS:
            if crf in done:
                continue
            wait_for_charger()
            stream = Path(args.streams) / video.name / f"{BASE_ARM}_crf{crf}.264"
            decoded = fair.decode_stream(stream)
            base = base_points[crf]
            if hashlib.sha256(decoded.tobytes()).hexdigest() != base["decoded_sha256"]:
                raise RuntimeError(f"{stream} does not decode to the anchor run's frames")
            started = time.time()
            filtered, choices = filter_video(model, source, decoded, video.width, video.height,
                                             device)
            size = stream.stat().st_size
            bits = size * 8 + SIDE_BITS * video.frames
            point = {"crf": crf, "bytes": size, "side_bits": SIDE_BITS * video.frames,
                     "bpp": bits / video.luma_pixels,
                     "mbps_30fps": bits / (video.frames / 30.0) / 1e6,
                     "base_psnr_yuv": base["psnr_yuv"], "base_bpp": base["bpp"]}
            point.update(fair.score_yuv(source, filtered, video.width, video.height))
            point["choices"] = choices
            point["off_frames"] = sum(c == OFF for c in choices)
            point["gain_db"] = point["psnr_yuv"] - base["psnr_yuv"]
            results["points"].setdefault(video.name, []).append(point)
            results["points"][video.name].sort(key=lambda p: p["crf"])
            write_json(out_path, results)
            print(f"[{video.name}] crf {crf}: {point['bpp']:.4f} bpp  PSNR_YUV "
                  f"{base['psnr_yuv']:.3f} -> {point['psnr_yuv']:.3f} ({point['gain_db']:+.3f} dB)"
                  f"  off {point['off_frames']}/{video.frames}  {time.time() - started:.0f} s",
                  flush=True)
    return 0


def verdict_from(summary: dict[str, Any], budget_ok: bool) -> str:
    """The plan's fixed rule (docs/PLAN_hybrid_pilot.md, "Verdict")."""
    if not budget_ok or summary["mean"] is None:
        return "INVALID"
    if summary["mean"] <= -5.0 and summary["robust_wins"] >= 3:
        return "GO"
    if summary["mean"] > -2.0:
        return "STOP"
    return "GRAY"


def cmd_verdict(args) -> int:
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = PostFilter(saved["config"]).eval()
    macs = macs_per_pixel(model)
    anchors = json.loads(Path(args.anchors).read_text(encoding="utf-8"))["points"]
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))["points"]
    report: dict[str, Any] = {"receiver_macs_per_pixel": macs, "budget_ok": macs <= BUDGET,
                              "arms": {}}
    lines = []
    for arm in fair.HEADLINE_ARMS:
        per_video, band_video, detail = {}, {}, {}
        for name, points in results.items():
            if len(points) != len(EVAL_CRFS):
                raise SystemExit(f"{name}: {len(points)} of {len(EVAL_CRFS)} points evaluated")
            test = fair.curve_of(points)
            cmp = fair.compare(fair.curve_of(anchors[name][arm]), test,
                               band=fair.streaming_band(test))
            per_video[name], band_video[name], detail[name] = (cmp["bd_rate"],
                                                               cmp.get("band_bd_rate"), cmp)
        report["arms"][arm] = {"full": fair.summarize(per_video),
                               "band": fair.summarize(band_video), "per_video": detail}
        s = report["arms"][arm]["full"]
        lines.append(f"{arm:16s} full: mean {s['mean']:+7.2f}%  median {s['median']:+7.2f}%  "
                     f"wins {s['wins']}/{s['videos']}  robust {s['robust_wins']}")
        for name in per_video:
            band = band_video[name]
            lines.append(f"    {name:12s} {per_video[name]:+7.2f}%  band "
                         + (f"{band:+7.2f}%" if band is not None else "   n/a"))
    for name, points in results.items():
        chosen = [c for p in points for c in p["choices"]]
        lines.append(f"{name}: filter off on {sum(c == OFF for c in chosen)}/{len(chosen)} "
                     f"frames; mean gain {np.mean([p['gain_db'] for p in points]):+.3f} dB")
    summary = report["arms"][BASE_ARM]["full"]
    report["verdict"] = verdict_from(summary, report["budget_ok"])
    head = (f"VERDICT: {report['verdict']}  (mean per-video BD-rate vs {BASE_ARM}: "
            f"{summary['mean']:+.2f}%, {summary['robust_wins']}/4 videos at <= -3%; "
            f"filter {macs:.0f} MAC/pixel, budget {'ok' if report['budget_ok'] else 'FAILED'})")
    text = "\n".join([head, *lines])
    print(text)
    write_json(args.out, report)
    Path(args.out).with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    return 0


def cmd_speed(args) -> int:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    wait_for_charger()                      # speed on battery would not be the real number
    model = load_model(args.checkpoint, device).half()
    h, w = 1080, 1920
    out = {"gpu": torch.cuda.get_device_name(0), "size": [w, h], "precision": "fp16"}
    for label, k in (("receiver_fps", 1), ("sender_fps_all_levels", LEVELS)):
        y = torch.rand(k, 1, h, w, device=device, dtype=torch.half)
        u = torch.rand(k, 1, h // 2, w // 2, device=device, dtype=torch.half)
        level = torch.arange(k, device=device)
        with torch.no_grad():
            for _ in range(5):
                model(y, u, u, level)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(args.frames):
                model(y, u, u, level)
            torch.cuda.synchronize()
        out[label] = args.frames / (time.perf_counter() - started)
    print(json.dumps(out, indent=1))
    if args.out:
        write_json(args.out, out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("macs")
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_macs)
    p = sub.add_parser("bench")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--steps", type=int, default=200)
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser("pairs-davis")
    p.add_argument("--pairs", type=Path, default=Path("C:/hybrid_scratch/pairs"))
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_pairs_davis)
    p = sub.add_parser("pairs-vimeo")
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--pairs", type=Path, default=Path("C:/hybrid_scratch/pairs"))
    p.add_argument("--scratch-dir", type=Path, default=Path("C:/hybrid_scratch/vimeo"))
    p.add_argument("--workers", type=int, default=10)
    p.set_defaults(func=cmd_pairs_vimeo)
    p = sub.add_parser("train")
    p.add_argument("--pairs", type=Path, default=Path("C:/hybrid_scratch/pairs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--sets", nargs="+", default=None, help="smoke tests only")
    p.add_argument("--max-steps", type=int, default=0, help="smoke tests only")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("eval")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--streams", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("verdict")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_verdict)
    p = sub.add_parser("speed")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_speed)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
