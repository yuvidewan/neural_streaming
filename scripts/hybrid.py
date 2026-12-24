"""The full hybrid codec (docs/PLAN_hybrid.md). Phase 1 commands.

    hybrid.py fit-map --checkpoint C --out configs/hybrid_sender.json
        Gate H1: fit the QP-to-level map on the 13 fitting clips of amendment 1a (4 held-out
        DAVIS training clips and the 9 DAVIS val sequences), x264 low-delay at CRF 18..46.
    hybrid.py eval-h1 --checkpoint C --map M --manifest D --anchors S.json --streams DIR --out R.json
        Gate H1 on the development streams: every frame is scored at all 15 levels and "off";
        the full search and the rule are both recorded. Resumable.
    hybrid.py verdict-h1 --anchors S.json --results R.json --out V.json
        BD-rate of the rule and of the full search against plain x264 low-delay; the bar.
    hybrid.py speed-h1 --checkpoint C [--out J]
        The sender's filter frames/s at 1080p (fp16) with the rule's 3 levels, next to 1 and 15.
    hybrid.py calib-int --checkpoint C --pairs DIR --out J
        Gate H2: the activation-scale quantile, chosen on the held-out training crops by the
        exact integer network's gain (amendment 1a: format details never use development video).
    hybrid.py train-int --checkpoint C --calib J --pairs DIR --out DIR
        Gate H2: fake-quantised fine-tuning from the pilot's best.pt, at most 2 GPU hours in all;
        the checkpoint kept is the best on the held-out crops scored by the exact integer network.
    eval-h1 ... --int-tables T.npz
        The same development run with the integer filter instead of the float one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from nvc.evaluation import fair  # noqa: E402
from nvc.hybrid import h264, intfilter as qi, sender  # noqa: E402
from nvc.hybrid import pairs as hp  # noqa: E402
from nvc.hybrid.filter import LEVELS, OFF, SIDE_BITS  # noqa: E402
from nvc.hybrid.pairs import ARM, is_holdout  # noqa: E402
import hybrid_pilot as pilot  # noqa: E402

FIT_CRFS = tuple(range(18, 47, 2))
DAVIS_VAL = ("bmx-trees", "car-roundabout", "dogs-scale", "drift-straight", "mallard-water",
             "pigs", "skate-park", "stunt", "upside-down")
H1_BAR = -8.28 + 0.5
PILOT_MEAN = -8.28


def write_json(path, data) -> None:
    pilot.write_json(Path(path), data)


def fitting_clips() -> list[str]:
    """Amendment 1a: the held-out DAVIS training clips and the DAVIS val sequences."""
    held = [n for n in pilot.davis_train_names() if is_holdout("davis", {"clip": n, "offset": 0})]
    if held != ["bus", "horsejump-high", "libby", "rollerblade"]:
        raise SystemExit(f"held-out clips changed: {held}")
    val = {p.name.rsplit("_", 1)[0] for p in (REPO / "data" / "frames" / "val").glob("*.png")}
    if set(DAVIS_VAL) != val:
        raise SystemExit(f"DAVIS val split changed: {sorted(val)}")
    return held + list(DAVIS_VAL)


def encode(raw: np.ndarray, width: int, height: int, crf: int, fps: float):
    """The x264 low-delay arm through pipes: (stream bytes, decoded flat 4:2:0)."""
    frames = raw.size // (width * height * 3 // 2)
    stream = fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}",
                         "-r", f"{fps:g}", "-i", "-", "-frames:v", str(frames),
                         *ARM.arguments(crf), "-threads", "4", "-pix_fmt", "yuv420p",
                         "-f", ARM.muxer, "-"], raw.tobytes())
    decoded = np.frombuffer(fair._pipe(["-f", ARM.muxer, "-i", "-", "-f", "rawvideo",
                                        "-pix_fmt", "yuv420p", "-"], stream), dtype=np.uint8)
    if decoded.size != raw.size:
        raise RuntimeError(f"crf {crf}: decoded {decoded.size} bytes, source {raw.size}")
    return stream, decoded


def frame_tensors(planes, f, device):
    return tuple(torch.from_numpy(np.ascontiguousarray(p[f])).to(device)[None, None]
                 for p in planes)


def cmd_fit_map(args) -> int:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    model = pilot.load_model(args.checkpoint, device)
    observations, per_clip = [], {}
    for name in fitting_clips():
        raw, w, h = pilot.davis_sequence(name)
        src = fair.split_planes(raw, w, h)
        per_clip[name] = {}
        for crf in FIT_CRFS:
            stream, decoded = encode(raw, w, h, crf, pilot.DAVIS_FPS)
            qps = [p.qp for p in h264.parse_stream(stream)]
            dec = fair.split_planes(decoded, w, h)
            if len(qps) != src[0].shape[0]:
                raise RuntimeError(f"{name} crf {crf}: {len(qps)} QPs for {src[0].shape[0]} frames")
            choices = []
            for f in range(len(qps)):
                _, psnr = sender.score_levels(model, frame_tensors(src, f, device),
                                              frame_tensors(dec, f, device))
                scores = {lv: sender.weighted(psnr[lv]) for lv in range(LEVELS)}
                scores[OFF] = sender.weighted(psnr[LEVELS])
                choices.append(sender.pick(scores))
            observations += list(zip(qps, choices))
            per_clip[name][crf] = {"qp": qps, "choice": choices}
            print(f"[{name}] crf {crf}: QP {min(qps):.0f}-{max(qps):.0f}, levels "
                  f"{sorted(set(choices))}", flush=True)
    fit = sender.fit_map(observations)
    out = {"_comment": "QP-to-level map for the sender's rule (docs/PLAN_hybrid.md, amendment "
                       "1a), fitted on the clips below; never on development or test video",
           "checkpoint": str(args.checkpoint), "clips": list(per_clip), "crfs": list(FIT_CRFS),
           "frames": len(observations),
           "off_frames": sum(c == OFF for _, c in observations), **fit}
    write_json(args.out, out)
    write_json(Path(args.out).with_suffix(".frames.json"), per_clip)
    print("map:", fit["map"])
    return 0


def cmd_eval_h1(args) -> int:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    model = pilot.load_model(args.checkpoint, device)
    if args.int_tables:
        model = int_runner(load_tables(args.int_tables), device)
    table = sender.load_map(args.map)
    videos = fair.load_manifest(args.manifest)
    anchors = json.loads(Path(args.anchors).read_text(encoding="utf-8"))["points"]
    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {
        "codec": f"x264 {pilot.BASE_ARM} + post-filter "
                 f"({args.int_tables or args.checkpoint})",
        "integer": bool(args.int_tables), "map": str(args.map), "rate": f"stream bytes + {SIDE_BITS} bits per frame",
        "points": {}}
    for video in videos:
        source = fair.read_yuv(video)
        src = fair.split_planes(source, video.width, video.height)
        done = {p["crf"] for p in results["points"].get(video.name, [])}
        base_points = {p["crf"]: p for p in anchors[video.name][pilot.BASE_ARM]}
        for crf in pilot.EVAL_CRFS:
            if crf in done:
                continue
            stream = Path(args.streams) / video.name / f"{pilot.BASE_ARM}_crf{crf}.264"
            decoded = fair.decode_stream(stream)
            base = base_points[crf]
            if hashlib.sha256(decoded.tobytes()).hexdigest() != base["decoded_sha256"]:
                raise RuntimeError(f"{stream} does not decode to the anchor run's frames")
            qps = h264.frame_qps(stream)
            dec = fair.split_planes(decoded, video.width, video.height)
            started = time.time()
            outs = {"rule": [p.copy() for p in dec], "full": [p.copy() for p in dec]}
            frames = []
            for f in range(video.frames):
                cand, psnr = sender.score_levels(model, frame_tensors(src, f, device),
                                                 frame_tensors(dec, f, device))
                scores = {lv: sender.weighted(psnr[lv]) for lv in range(LEVELS)}
                scores[OFF] = sender.weighted(psnr[LEVELS])
                full = sender.pick(scores)
                predicted = sender.predicted_level(table, qps[f])
                tried = sender.candidates(predicted)
                rule = sender.pick({**{lv: scores[lv] for lv in tried}, OFF: scores[OFF]})
                for key, choice in (("rule", rule), ("full", full)):
                    if choice != OFF:
                        for o, c in zip(outs[key], cand):
                            o[f] = c[choice, 0].cpu().numpy()
                frames.append({"qp": qps[f], "predicted": predicted, "rule": rule, "full": full,
                               "psnr": [[round(float(x), 5) for x in row] for row in psnr]})
            size = stream.stat().st_size
            bits = size * 8 + SIDE_BITS * video.frames
            point = {"crf": crf, "bytes": size, "bpp": bits / video.luma_pixels,
                     "base_psnr_yuv": base["psnr_yuv"], "frames": frames}
            for key in ("rule", "full"):
                n = outs[key][0].shape[0]
                flat = np.concatenate([p.reshape(n, -1) for p in outs[key]], axis=1).ravel()
                point[key] = fair.score_yuv(source, flat, video.width, video.height)
            point["same_choice"] = sum(fr["rule"] == fr["full"] for fr in frames)
            results["points"].setdefault(video.name, []).append(point)
            results["points"][video.name].sort(key=lambda p: p["crf"])
            write_json(out_path, results)
            print(f"[{video.name}] crf {crf}: base {base['psnr_yuv']:.3f}  full "
                  f"{point['full']['psnr_yuv']:.3f}  rule {point['rule']['psnr_yuv']:.3f}  "
                  f"same {point['same_choice']}/{video.frames}  {time.time() - started:.0f} s",
                  flush=True)
    return 0


def curve(points, key) -> list[dict[str, Any]]:
    return [{"bpp": p["bpp"], **p[key]} for p in points]


def cmd_verdict_h1(args) -> int:
    anchors = json.loads(Path(args.anchors).read_text(encoding="utf-8"))["points"]
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))["points"]
    report: dict[str, Any] = {"bar_mean": H1_BAR, "pilot_mean": PILOT_MEAN}
    lines = []
    for key in ("full", "rule"):
        per_video, band, same, total = {}, {}, 0, 0
        for name, points in results.items():
            if len(points) != len(pilot.EVAL_CRFS):
                raise SystemExit(f"{name}: {len(points)} of {len(pilot.EVAL_CRFS)} points")
            test = fair.curve_of(curve(points, key))
            cmp = fair.compare(fair.curve_of(anchors[name][pilot.BASE_ARM]), test,
                               band=fair.streaming_band(test))
            per_video[name], band[name] = cmp["bd_rate"], cmp.get("band_bd_rate")
            same += sum(p["same_choice"] for p in points)
            total += sum(len(p["frames"]) for p in points)
        report[key] = {"full": fair.summarize(per_video), "band": fair.summarize(band),
                       "per_video": per_video, "per_video_band": band}
        s = report[key]["full"]
        lines.append(f"{key:5s} mean {s['mean']:+7.2f}%  median {s['median']:+7.2f}%  robust "
                     f"{s['robust_wins']}/{s['videos']}  "
                     + "  ".join(f"{n} {v:+.2f}%" for n, v in per_video.items()))
        if key == "rule":
            report["same_choice"] = same / total
    report["passed"] = report["rule"]["full"]["mean"] <= H1_BAR
    head = (f"GATE H1: {'PASSED' if report['passed'] else 'FAILED'}  (rule mean "
            f"{report['rule']['full']['mean']:+.2f}%, bar {H1_BAR:+.2f}%; full search rerun "
            f"{report['full']['full']['mean']:+.2f}%, pilot {PILOT_MEAN:+.2f}%; same level as the "
            f"full search on {100 * report['same_choice']:.1f}% of frames)")
    text = "\n".join([head, *lines])
    print(text)
    write_json(args.out, report)
    Path(args.out).with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    return 0


def cmd_speed_h1(args) -> int:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    model = pilot.load_model(args.checkpoint, device).half()
    h, w = 1080, 1920
    out = {"gpu": torch.cuda.get_device_name(0), "size": [w, h], "precision": "fp16"}
    for k in (1, 3, LEVELS):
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
        out[f"fps_{k}_levels"] = args.frames / (time.perf_counter() - started)
    print(json.dumps(out, indent=1))
    if args.out:
        write_json(args.out, out)
    return 0


# --------------------------------------------------------------------------------------------
# gate H2: the integer filter
# --------------------------------------------------------------------------------------------

INT_HOURS = 1.5               # fine-tuning; with calibration and checks, at most 2 GPU hours
INT_LR = 5e-5
INT_DECAY_AT = 0.75           # lr x 0.1 for the last quarter
INT_VALIDATE_MINUTES = 15
AVERAGE = 0.9995              # `--average`: the running average's share kept per step
ROUNDING = 1 / 12 / 255 ** 2  # `--loss db`: the squared error of rounding the output to 8 bits
DB_LOSS_SCALE = 4e-4          # about the squared error in training, so that gradients keep their size
QUANTILES = (0.999, 0.9999, 0.99999, 1.0)
SETS = ("davis", "vimeo4", "vimeo5")


def save_tables(path: Path, tables) -> None:
    flat = {"meta": np.frombuffer(json.dumps({k: v for k, v in tables.items()
                                               if k != "layers"}).encode(), dtype=np.uint8)}
    for name, layer in tables["layers"].items():
        for key, value in layer.items():
            flat[f"{name}.{key}"] = np.asarray(value)
    np.savez(path, **flat)


def load_tables(path: Path):
    data = np.load(path)
    tables = json.loads(bytes(data["meta"]).decode())
    tables["layers"] = {}
    for key in data.files:
        if key == "meta":
            continue
        name, field = key.split(".")
        tables["layers"].setdefault(name, {})[field] = data[key]
    return tables


def int_runner(tables, device, chunk: int = 5):
    tt = qi.tables_to_torch(tables, device)

    def run(y, u, v, level):
        outs = [qi.int_forward_torch(tt, y[i:i + chunk], u[i:i + chunk], v[i:i + chunk],
                                     level[i:i + chunk], fp32=device.type == "cuda")
                for i in range(0, len(level), chunk)]
        return tuple(torch.cat([o[j] for o in outs]) for j in range(3))
    return run


def crops_gain(run, val, device, batch: int = 64) -> float:
    """Mean held-out gain (dB, 6:1:1) of a function on uint8 planes over the fixed crops."""
    gains = []
    for i in range(0, len(val[2]), batch):
        luma, chroma = val[0][i:i + batch].to(device), val[1][i:i + batch].to(device)
        level = val[2][i:i + batch].to(device)
        out = run(luma[:, 1:2], chroma[:, 2:3], chroma[:, 3:4], level)
        src, dec = pilot.split_batch(luma, chroma)
        out = tuple(o.float().div(255.0) for o in out)
        base = pilot.weighted_mse(dec, src).clamp_min(1e-12)
        gains.append(10.0 * torch.log10(base / pilot.weighted_mse(out, src).clamp_min(1e-12)))
    return float(torch.cat(gains).mean())


def calibration_batches(pairs: Path, device, count: int = 16, batch: int = 32, seed: int = 7):
    """Training crops (never held-out ones) for the activation scales, fixed by a seed."""
    import random
    data = hp.PairDataset(pairs, list(SETS), 256, holdout="exclude")
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        items = [data[rng.randrange(len(data))] for _ in range(batch)]
        luma = torch.stack([i[0] for i in items]).to(device)
        chroma = torch.stack([i[1] for i in items]).to(device)
        level = torch.tensor([i[2] for i in items], device=device)
        _, dec = pilot.split_batch(luma, chroma)
        out.append((*dec, level))
    return out


def fresh_qat(checkpoint: Path, device) -> qi.QATFilter:
    return qi.QATFilter(pilot.load_model(checkpoint, device)).to(device)


def cmd_calib_int(args) -> int:
    device = torch.device("cuda")
    val = pilot.validation_crops(args.pairs, list(SETS), 256)
    batches = calibration_batches(args.pairs, device)
    float_model = pilot.load_model(args.checkpoint, device)
    report = {"float_gain_db": pilot.validation_gain(float_model, val, device), "quantiles": {}}
    print(f"float filter: {report['float_gain_db']:+.4f} dB", flush=True)
    for q in QUANTILES:
        qat = fresh_qat(args.checkpoint, device).eval()
        scales = qi.calibrate(qat, batches, quantile=q)
        gain = crops_gain(int_runner(qi.export_int(qat), device), val, device)
        report["quantiles"][str(q)] = {"int_gain_db": gain, **scales}
        print(f"quantile {q}: integer {gain:+.4f} dB  mean s_h {float(np.mean(scales['s_h'])):.5f}", flush=True)
    best = max(report["quantiles"], key=lambda k: report["quantiles"][k]["int_gain_db"])
    report["chosen_quantile"] = float(best)
    write_json(args.out, report)
    print(f"chosen quantile {best}", flush=True)
    return 0


def started_qat(path: Path, device) -> qi.QATFilter:
    """An integer filter trained before (`int_best.pt`): its weights and its activation scales. The
    bias of its first layer holds the centring already."""
    saved = torch.load(path, map_location=device, weights_only=False)
    qat = qi.QATFilter(pilot.load_model(path, device), centre_head=False).to(device)
    qat.s_h.copy_(torch.tensor(saved["s_h"], device=device))
    qat.s_r.copy_(torch.tensor(saved["s_r"], device=device))
    return qat


def int_loss(out_planes, src, kind: str = "mse") -> torch.Tensor:
    """`mse`: the mean squared error, 6:1:1. `db`: the mean over the crops of the logarithm of that
    error, so that every crop counts by its dB (docs/PLAN_more_savings.md, step 3, trial C)."""
    each = pilot.weighted_mse(out_planes, src)
    return each.mean() if kind == "mse" else DB_LOSS_SCALE * torch.log(each + ROUNDING).mean()


def cmd_train_int(args) -> int:
    import copy
    import math
    import random
    if not args.start and not (args.checkpoint and args.calib):
        raise SystemExit("train-int needs --start, or --checkpoint and --calib")
    device = torch.device(args.device)
    torch.manual_seed(0)
    random.seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.start:                              # step 3 of the savings plan: go on from an integer filter
        qat = started_qat(args.start, device)
        scales = {"start": str(args.start)}
    else:
        calib = json.loads(Path(args.calib).read_text(encoding="utf-8"))
        qat = fresh_qat(args.checkpoint, device)
        scales = qi.calibrate(qat.eval(), calibration_batches(args.pairs, device),
                              quantile=calib["chosen_quantile"],
                              last_positive=args.last_positive)   # decision of 2026-12-21
    if args.learn_scales:                       # learned step sizes (decision of 2026-12-16)
        qat.learn_scales()
    qat.train()
    checked = copy.deepcopy(qat).requires_grad_(False) if args.average else qat    # what is checked and exported
    val = pilot.validation_crops(args.pairs, list(SETS), 256)
    data = hp.PairDataset(args.pairs, list(SETS), 256, holdout="exclude")
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True, num_workers=args.workers,
                                         drop_last=True, persistent_workers=args.workers > 0,
                                         pin_memory=not args.no_pin)
    params = [p for n, p in qat.named_parameters() if p.requires_grad and not n.startswith("log_s_")]
    groups = [{"params": params, "base_lr": INT_LR}]
    if args.learn_scales:
        groups.append({"params": [qat.log_s_h, qat.log_s_r], "base_lr": args.scale_lr})
    optimizer = torch.optim.Adam(groups, lr=INT_LR)
    state = {"seconds": 0.0, "step": 0, "validation": [], "best": -math.inf, "scales": scales,
             "learn_scales": bool(args.learn_scales), "scale_lr": args.scale_lr, "hours": args.hours,
             "average": bool(args.average), "cosine": bool(args.cosine), "loss": args.loss}
    latest = out / "latest.pt"                  # only with --resume

    def validate() -> None:
        checked.eval()
        checked.sync_scales()
        tables = qi.export_int(checked)
        gain = crops_gain(int_runner(tables, device), val, device)
        qat.train()
        state["validation"].append({"step": state["step"], "hours": state["seconds"] / 3600,
                                    "int_gain_db": gain})
        better = gain > state["best"]
        if better:
            state["best"] = gain
            torch.save({"model": checked.base.state_dict(), "config": checked.config,
                        "s_h": checked.s_h.tolist(), "s_r": checked.s_r.tolist(), "step": state["step"],
                        "int_gain_db": gain}, out / "int_best.pt")
            save_tables(out / "int_tables.npz", tables)
        print(f"  [held-out, integer] step {state['step']}: {gain:+.4f} dB"
              f"{'  new best' if better else ''}", flush=True)
        write_json(out / "state.json", state)
        if args.resume:
            torch.save({"qat": qat.state_dict(), "checked": checked.state_dict(), "optimizer": optimizer.state_dict(),
                        "state": state}, out / "latest.tmp")
            (out / "latest.tmp").replace(latest)

    if args.resume and latest.is_file():
        saved = torch.load(latest, map_location=device, weights_only=False)
        qat.load_state_dict(saved["qat"])
        checked.load_state_dict(saved["checked"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        print(f"resumed at step {state['step']}, {state['seconds'] / 3600:.2f} h", flush=True)
    else:
        validate()
    budget = args.hours * 3600
    tick = last = time.time()
    window = []
    while state["seconds"] < budget:
        for luma, chroma, level in loader:
            if args.cosine:
                decay = 0.5 * (1 + math.cos(math.pi * min(state["seconds"] / budget, 1.0)))
            else:
                decay = 0.1 if state["seconds"] >= INT_DECAY_AT * budget else 1.0
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * decay
            luma, chroma = luma.to(device, non_blocking=True), chroma.to(device, non_blocking=True)
            src, dec = pilot.split_batch(luma, chroma)
            optimizer.zero_grad(set_to_none=True)
            out_planes = qat(*dec, level.to(device))
            loss = int_loss(out_planes, src, args.loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            qat.sync_scales()
            if args.average:
                with torch.no_grad():
                    torch._foreach_lerp_(list(checked.parameters()), list(qat.parameters()), 1 - AVERAGE)
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"non-finite loss at step {state['step']}")
            now = time.time()
            state["seconds"] += now - tick
            tick = now
            state["step"] += 1
            window.append(float(loss.detach()))
            if state["step"] % 2000 == 0:
                print(f"  step {state['step']:7d}  loss {np.mean(window):.3e}  "
                      f"{state['seconds'] / 3600:.2f} h", flush=True)
                window = []
            if now - last > INT_VALIDATE_MINUTES * 60:
                validate()
                last = tick = time.time()
            if state["seconds"] >= budget:
                break
    validate()
    print(f"integer fine-tuning done: {state['step']} steps; best held-out integer gain "
          f"{state['best']:+.4f} dB", flush=True)
    return 0



def export_web(tables, out: Path) -> dict[str, Any]:
    """Integer tables -> web/hybrid/model/{filter.json, filter.bin} for filter.js: per layer the
    weights packed four int8 to a little-endian u32 ([out][tap][word]) and M, k, C as int32."""
    out.mkdir(parents=True, exist_ok=True)
    blob, layers = bytearray(), []
    names = ["head"] + [f"body{i}" for i in range(2 * tables["blocks"])] + ["tail"]
    for name in names:
        L = tables["layers"][name]
        w = np.asarray(L["w"], dtype=np.int8)                     # [O, I, 3, 3]
        if w.shape[1] % 4:          # the upscaler's head has 6 inputs: zero weights pad it to 8
            w = np.concatenate([w, np.zeros((w.shape[0], 4 - w.shape[1] % 4, 3, 3), np.int8)], 1)
        o, i = w.shape[:2]
        packed = np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(o, 9, i // 4, 4))
        words = packed.view(np.uint32).reshape(-1)                 # little-endian bytes
        m = np.atleast_2d(np.asarray(L["M"], dtype=np.int32))
        q = np.concatenate([m.ravel(), np.atleast_2d(np.asarray(L["k"], dtype=np.int32)).ravel(),
                            np.atleast_2d(np.asarray(L["C"], dtype=np.int32)).ravel()])
        mode = ("head" if name == "head" else "tail" if name == "tail"
                else "relu" if int(name[4:]) % 2 == 0 else "add")
        entry = {"name": name, "mode": mode, "in_words": i // 4, "out_ch": o,
                 "levels": int(m.shape[0]), "w_offset": len(blob), "w_words": int(words.size)}
        blob += words.astype("<u4").tobytes()
        entry.update(q_offset=len(blob), q_words=int(q.size))
        blob += q.astype("<i4").tobytes()
        layers.append(entry)
    meta = {"config": tables["config"], "frac": tables["frac"], "layers": layers,
            "sha256": hashlib.sha256(bytes(blob)).hexdigest()}
    (out / "filter.bin").write_bytes(bytes(blob))
    write_json(out / "filter.json", meta)
    return meta


def cmd_export_web(args) -> int:
    meta = export_web(load_tables(args.tables), Path(args.out))
    print(f"exported {len(meta['layers'])} layers, sha256 {meta['sha256'][:16]}", flush=True)
    return 0



H3_VIDEOS = ("CityAlley", "FlowerKids", "RaceNight", "SunBath")


def cmd_h3_streams(args) -> int:
    """Amendment 1a: the four development videos scaled to 1280x720 (and kept at 1920x1080 for
    the RTX test), played back to back, x264 low-delay arm at CRF 30, 30 frames/s."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = {v.name: v for v in fair.load_manifest(args.manifest)}
    raw = np.concatenate([fair.read_yuv(videos[n]) for n in H3_VIDEOS])
    w, h = videos[H3_VIDEOS[0]].width, videos[H3_VIDEOS[0]].height
    report = {}
    for label, size in (("720p", (1280, 720)), ("1080p", (w, h))):
        scale = [] if size == (w, h) else ["-vf", f"scale={size[0]}:{size[1]}"]
        frames = raw.size // (w * h * 3 // 2)
        stream = fair._pipe(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                             "-r", "30", "-i", "-", "-frames:v", str(frames), *scale,
                             *ARM.arguments(30), "-threads", "4", "-pix_fmt", "yuv420p",
                             "-f", ARM.muxer, "-"], raw.tobytes())
        path = out / f"h3_{label}.264"
        path.write_bytes(stream)
        report[label] = {"file": path.name, "frames": frames, "size": list(size),
                         "bytes": len(stream), "sha256": hashlib.sha256(stream).hexdigest()}
        print(f"{path}: {frames} frames, {len(stream)} bytes", flush=True)
    write_json(out / "h3_streams.json", report)
    return 0



def cmd_verify_web(args) -> int:
    """Gate H2: compare the browser's SHA-256 of every decoded and every filtered frame (level
    f % 15) with ffmpeg's decode and the exact integer reference."""
    device = torch.device(args.device)
    tables = load_tables(args.tables)
    temporal, up = bool(tables["config"].get("temporal")), bool(tables["config"].get("up"))
    # the phase-2 forms (temporal filter, upscaler) take the exact int8 path on CUDA
    run = int_runner(tables, device) if device.type == "cuda" and not (temporal or up) else None
    tt = qi.tables_to_torch(tables, device)
    web = json.loads(Path(args.results).read_text(encoding="utf-8"))
    report = {"gpu": web.get("gpu"), "streams": {}, "frames": 0, "decode_mismatch": 0,
              "filter_mismatch": 0}
    for key, rows in web["streams"].items():
        stream = Path(args.streams) / f"{key}.264"
        pics = h264.parse_stream(stream.read_bytes())
        decoded = fair.decode_stream(stream)
        w, h = args.width, args.height
        n = decoded.size // (w * h * 3 // 2)
        planes = fair.split_planes(decoded, w, h)
        bad_dec = bad_out = 0
        for f, row in enumerate(rows):
            frame = decoded.reshape(n, -1)[f]
            if hashlib.sha256(frame.tobytes()).hexdigest() != row["in"]:
                bad_dec += 1
            y, u, v = frame_tensors(planes, f, device)
            level = torch.tensor([row["level"]], device=device)
            if run is not None:
                out = run(y, u, v, level)
            else:
                prev = None
                if temporal:   # the previous frame in display order; itself at f = 0 and IDR
                    g = f if f == 0 or pics[f].idr_period != pics[f - 1].idr_period else f - 1
                    prev = frame_tensors(planes, g, device)
                out = qi.int_forward_torch(tt, y, u, v, level, prev=prev,
                                           int8=device.type == "cuda")
            flat = np.concatenate([o[0, 0].cpu().numpy().ravel() for o in out])
            if hashlib.sha256(flat.tobytes()).hexdigest() != row["out"]:
                bad_out += 1
        report["streams"][key] = {"frames": len(rows), "expected": len(pics),
                                  "decode_mismatch": bad_dec, "filter_mismatch": bad_out}
        report["frames"] += len(rows)
        report["decode_mismatch"] += bad_dec
        report["filter_mismatch"] += bad_out
        print(f"{key}: {len(rows)}/{len(pics)} frames, decode mismatches {bad_dec}, filter "
              f"mismatches {bad_out}", flush=True)
    report["bit_exact"] = report["frames"] > 0 and report["filter_mismatch"] == 0         and report["decode_mismatch"] == 0
    write_json(args.out, report)
    print(f"bit-exact: {report['bit_exact']} ({report['frames']} frames)", flush=True)
    return 0



H2_BAR_POINTS = 1.0


def cmd_verdict_h2(args) -> int:
    """Gate H2 (BD-rate part): the integer filter's full search against the float filter's
    (the pilot's -8.28%), at most 1.0 point worse. The integer rule is reported too."""
    anchors = json.loads(Path(args.anchors).read_text(encoding="utf-8"))["points"]
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    if not results.get("integer"):
        raise SystemExit("these are not integer-filter results")
    report: dict[str, Any] = {"float_full_mean": PILOT_MEAN,
                              "bar_mean": PILOT_MEAN + H2_BAR_POINTS}
    for key in ("full", "rule"):
        per_video = {}
        for name, points in results["points"].items():
            if len(points) != len(pilot.EVAL_CRFS):
                raise SystemExit(f"{name}: {len(points)} of {len(pilot.EVAL_CRFS)} points")
            test = fair.curve_of(curve(points, key))
            per_video[name] = fair.compare(fair.curve_of(anchors[name][pilot.BASE_ARM]), test,
                                           band=fair.streaming_band(test))["bd_rate"]
        report[key] = {"full": fair.summarize(per_video), "per_video": per_video}
    report["passed"] = report["full"]["full"]["mean"] <= report["bar_mean"]
    text = (f"GATE H2 (BD-rate): {'PASSED' if report['passed'] else 'FAILED'}  (integer full "
            f"search {report['full']['full']['mean']:+.2f}%, float {PILOT_MEAN:+.2f}%, bar "
            f"{report['bar_mean']:+.2f}%; integer with the sender rule "
            f"{report['rule']['full']['mean']:+.2f}%)\n"
            + "\n".join(f"  {k}: " + "  ".join(f"{n} {v:+.2f}%" for n, v in
                                                report[k]["per_video"].items())
                         for k in ("full", "rule")))
    print(text)
    write_json(args.out, report)
    Path(args.out).with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit-map")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_fit_map)
    p = sub.add_parser("eval-h1")
    for name in ("checkpoint", "map", "manifest", "anchors", "streams", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--int-tables", type=Path)
    p.set_defaults(func=cmd_eval_h1)
    p = sub.add_parser("calib-int")
    for name in ("checkpoint", "pairs", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.set_defaults(func=cmd_calib_int)
    p = sub.add_parser("h3-streams")
    for name in ("manifest", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.set_defaults(func=cmd_h3_streams)
    p = sub.add_parser("verdict-h2")
    for name in ("anchors", "results", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.set_defaults(func=cmd_verdict_h2)
    p = sub.add_parser("verify-web")
    for name in ("results", "tables", "streams", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_verify_web)
    p = sub.add_parser("export-web")
    for name in ("tables", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.set_defaults(func=cmd_export_web)
    p = sub.add_parser("train-int")
    for name in ("pairs", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="the float filter to start from, with --calib")
    p.add_argument("--calib", type=Path)
    p.add_argument("--start", type=Path, help="instead: go on from an integer filter (its int_best.pt)")
    p.add_argument("--average", action="store_true", help="check and export the running average of the weights")
    p.add_argument("--cosine", action="store_true", help="the learning rate falls along a cosine to 0")
    p.add_argument("--loss", choices=["mse", "db"], default="mse")
    p.add_argument("--resume", action="store_true", help="save at every check, and go on from there")
    p.add_argument("--device", default="cuda")
    p.add_argument("--learn-scales", action="store_true", help="learned activation step sizes")
    p.add_argument("--last-positive", action="store_true",
                   help="calibrate the last stream point by its positive part (2026-12-21)")
    p.add_argument("--scale-lr", type=float, default=1e-4, help="Adam lr of the log scales")
    p.add_argument("--hours", type=float, default=INT_HOURS)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-pin", action="store_true")
    p.set_defaults(func=cmd_train_int)
    p = sub.add_parser("verdict-h1")
    for name in ("anchors", "results", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.set_defaults(func=cmd_verdict_h1)
    p = sub.add_parser("speed-h1")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_speed_h1)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
