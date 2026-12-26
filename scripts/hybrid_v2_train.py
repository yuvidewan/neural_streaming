"""Phase-2 training (docs/PLAN_hybrid.md, amendments 1b and 1b-2 and their addenda): the full,
light and temporal filters, the full and light 2x upscalers, and `full_fix` (full v2 again with
the calibration fix of 2026-12-19, gate H5's baseline).

Integer-aware from step 0: the model is a `QATFilter` (fake quantisation exactly as in the H2
fine-tune) on a freshly initialised `PostFilter`. Activation scales are calibrated per channel
(quantile 0.9999) on fixed training crops (seed 7) at step 0, densely by step until step 32,000,
then every 2,000 steps until 50% of the run, then frozen (`calibration_due`, since 2026-12-17;
the filters full and light v2 were trained under the older schedule: 0.5-4% and every 5% of the
run); each calibration logs the loss on fixed crops just before and after it. Adam 5e-4, x0.1
at 75% of the hours, batch 32, crops of 256, seed 0, gradient clipping at 1. The checkpoint is the best on held-out crops scored every 15 minutes by the exact
integer reference. Batches draw 70% camera, 15% screen and 15% animation frames (addendum).
The run resumes from its last 15-minute save after a stop.

    python scripts/hybrid_v2_train.py --model full --out C:/hybrid_scratch/v2_full

Upscaler runs read their pairs from C:/hybrid_scratch/pairs_v2 (the up_* sets).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_pilot as pilot  # noqa: E402
from hybrid import ROUNDING, int_loss, save_tables, write_json  # noqa: E402
from nvc.hybrid import intfilter as qi  # noqa: E402
from nvc.hybrid import pairs as hp  # noqa: E402
from nvc.hybrid.filter import PostFilter, UpFilter, bilinear2x_int  # noqa: E402

MODELS = {"full": {"channels": 48, "hours": 12.0, "kind": "filter"},
          "light": {"channels": 32, "hours": 8.0, "kind": "filter"},
          "temporal": {"channels": 48, "hours": 12.0, "kind": "temporal"},
          # gate H5's baseline: full v2 trained again with the temporal run's recipe, the
          # calibration fix of 2026-12-19 included (user's decision of 2026-12-19)
          "full_fix": {"channels": 48, "hours": 12.0, "kind": "filter"},
          # light v2 trained again with full_fix's recipe, its last quarter with trial C's loss
          # (--loss db; docs/PLAN_more_savings.md, step 3)
          "light_fix": {"channels": 32, "hours": 8.0, "kind": "filter"},
          "up_full": {"channels": 48, "hours": 12.0, "kind": "up"},
          "up_light": {"channels": 32, "hours": 8.0, "kind": "up"}}
FILTER_GROUPS = {"camera": (["davis_v2", "vimeo4_v2", "vimeo5_v2", "davis360_v2"], 0.70),
                 "screen": (["screen_v2"], 0.15),
                 "animation": (["anim_v2", "anim_half_v2"], 0.15)}
UP_GROUPS = {"camera": (["up_davis", "up_vimeo4", "up_vimeo5"], 0.70),
             "screen": (["up_screen"], 0.15),
             "animation": (["up_anim"], 0.15)}
DEFAULT_PAIRS = {"filter": Path("D:/hybrid_pairs"), "temporal": Path("D:/hybrid_pairs"),
                 "up": Path("C:/hybrid_scratch/pairs_v2")}
GROUPS = FILTER_GROUPS
KIND = "filter"
LR, DECAY_AT, BATCH, CROP, QUANTILE = 5e-4, 0.75, 32, 256, 0.9999
CALIB_UNTIL = 0.50                 # share of the run's hours after which the scales are frozen
DENSE_UNTIL, CALIB_EVERY_STEPS = 32000, 2000
CALIBRATION_SCHEDULE = ("dense to step 32,000, then every 2,000 steps to 50% (2026-12-17b); "
                        "last stream point by its positive part (2026-12-19)")


def dense_calibration_steps() -> list[int]:
    """Calibrations by step early on, when the activations move fastest (2026-12-17): every 250
    steps to 4,000, every 500 to 8,000, every 1,000 to 16,000, every 2,000 to 32,000. After that,
    every 2,000 steps until 50% of the run (`calibration_due`).

    A clipped value gets no gradient, so between calibrations the values past a clamp drift
    unchecked and the model comes to depend on the clipping. The first upscaler run (2026-12-16)
    kept each set of scales for 4,000 steps or more (calibrations at 0.5, 1, 2, 3 and 4% of the
    run, the first full run's fix of 2026-12-10): at the first one 14.5% of a point's values were
    past its clamp, the model's unclamped path was worse than plain bilinear, the new scales
    more than doubled the loss, the last residual stream went negative everywhere and the
    network never learned again. With a calibration every 250 steps the share past the clamps
    stayed near 0.05% and no calibration moved the loss (diagnosis, 2026-12-17)."""
    out: list[int] = []
    for every, start, until in ((250, 0, 4000), (500, 4000, 8000), (1000, 8000, 16000),
                                (2000, 16000, DENSE_UNTIL)):
        out += list(range(start + every, until + 1, every))
    return out


CALIB_STEPS = frozenset(dense_calibration_steps())


def calibration_due(step: int, seconds: float, budget: float) -> bool:
    """A scheduled calibration at this step: the dense steps to 32,000, then every 2,000 steps,
    while the run is under 50% of its hours (then the scales are frozen).

    The restarted upscaler (2026-12-17) calibrated every 5% of the run after step 32,000, i.e.
    every 40,000-odd steps. Calibrations 2,000 to 13,000 steps apart all moved the loss by 0.2%
    or less; the first one after a 43,000-step gap freed five channels that had come back to
    life 100% clipped, moved the loss +200% and killed the model (user's decision: every 2,000
    steps until 50%)."""
    if seconds >= CALIB_UNTIL * budget:
        return False
    return step in CALIB_STEPS or (step > DENSE_UNTIL and step % CALIB_EVERY_STEPS == 0)
SHOCK_CROPS = 4                    # batches of fixed training crops, loss before/after calibrations
LOADER_RESTARTS = 20
VALIDATE_MINUTES = 15
VALIDATION_CROPS = 1024


SMOKE = False      # --smoke: train on whichever sets are complete (never for a real run)


def sets_all(root: Path) -> list[str]:
    names = [s for group, _ in GROUPS.values() for s in group]
    if SMOKE:
        return [s for s in names if hp.is_complete(root, s)]
    missing = [s for s in names if not hp.is_complete(root, s)]
    if missing:
        raise SystemExit(f"pair sets not complete in {root}: {missing}")
    return names


def sample_weights(data: hp.PairDataset) -> torch.Tensor:
    """Per frame item: its group's share divided by the group's frame count (shares are
    renormalised over the groups present, which matters only in smoke tests)."""
    group_of = {s: g for g, (names, _) in GROUPS.items() for s in names}
    counts = np.diff(np.concatenate([[0], data.cumulative]))
    item_group = [group_of[data.names[s]] for s, _, _ in data.items]
    totals: dict[str, int] = {}
    for g, c in zip(item_group, counts):
        totals[g] = totals.get(g, 0) + int(c)
    share = sum(GROUPS[g][1] for g in totals)
    per_item = [GROUPS[g][1] / share / totals[g] for g in item_group]
    return torch.from_numpy(np.repeat(per_item, counts)).double()


class EndlessSampler(torch.utils.data.Sampler):
    """Weighted draws with replacement, made in chunks (no huge index list in memory)."""

    def __init__(self, weights: torch.Tensor, seed: int = 0, chunk: int = 1 << 16):
        self.weights, self.chunk = weights, chunk
        self.gen = torch.Generator().manual_seed(seed)

    def __iter__(self):
        while True:
            yield from torch.multinomial(self.weights, self.chunk, replacement=True,
                                         generator=self.gen).tolist()


def dataset(root: Path, holdout: str):
    if KIND == "up":
        return hp.UpPairDataset(root, sets_all(root), CROP, holdout=holdout)
    return hp.PairDataset(root, sets_all(root), CROP, holdout=holdout, temporal=KIND == "temporal")


def collate(items: list) -> tuple:
    """A list of dataset items -> one batch (tensors stacked, levels as a long tensor)."""
    return tuple(torch.stack(list(parts)) if torch.is_tensor(parts[0]) else torch.tensor(parts)
                 for parts in zip(*items))


def unpack(batch: tuple, device) -> tuple:
    """A batch -> (inputs (y, u, v) in [0, 1], prev or None, target (y, u, v), level)."""
    batch = [t.to(device, non_blocking=True) for t in batch]
    level = batch[-1]
    if KIND == "up":
        ys, yd, cs, cd = (t.float().div_(255.0) for t in batch[:4])
        return (yd, cd[:, 0:1], cd[:, 1:2]), None, (ys, cs[:, 0:1], cs[:, 1:2]), level
    luma, chroma = batch[0].float().div_(255.0), batch[1].float().div_(255.0)
    src = (luma[:, 0:1], chroma[:, 0:1], chroma[:, 1:2])
    dec = (luma[:, 1:2], chroma[:, 2:3], chroma[:, 3:4])
    prev = (luma[:, 2:3], chroma[:, 4:5], chroma[:, 5:6]) if KIND == "temporal" else None
    return dec, prev, src, level


def validation_crops(root: Path) -> tuple:
    """Fixed held-out crops, in the same group shares, from a fixed seed: (batch tuple, the
    group of each crop)."""
    held = dataset(root, "only")
    weights = sample_weights(held)
    gen = torch.Generator().manual_seed(20261210)
    picks = torch.multinomial(weights, VALIDATION_CROPS, replacement=False, generator=gen)
    state = random.getstate()
    random.seed(20261210)
    items = [held[int(i)] for i in picks]
    random.setstate(state)
    group_of = {s: g for g, (names, _) in GROUPS.items() for s in names}
    groups = [group_of[held.names[held.items[int(np.searchsorted(held.cumulative, int(i),
                                                                  side="right"))][0]]]
              for i in picks]
    return collate(items), groups


def calibration_batches(root: Path, device, count: int = 16, seed: int = 7) -> list:
    data = dataset(root, "exclude")
    weights = sample_weights(data)
    gen = torch.Generator().manual_seed(seed)
    state = random.getstate()
    random.seed(seed)
    out = []
    for _ in range(count):
        items = [data[int(i)] for i in torch.multinomial(weights, BATCH, generator=gen)]
        dec, prev, _, level = unpack(collate(items), device)
        out.append((*dec, level, *(prev or ())))
    random.setstate(state)
    return out


def shock_batches(root: Path, device, count: int = SHOCK_CROPS, seed: int = 11) -> list:
    """Fixed training crops with their targets, to log the loss just before and just after each
    calibration (a calibration that moves it is a shock to the model)."""
    data = dataset(root, "exclude")
    weights = sample_weights(data)
    gen = torch.Generator().manual_seed(seed)
    state = random.getstate()
    random.seed(seed)
    out = [unpack(collate([data[int(i)] for i in torch.multinomial(weights, BATCH, generator=gen)]),
                  device) for _ in range(count)]
    random.setstate(state)
    return out


@torch.no_grad()
def fixed_loss(qat, crops) -> float:
    """Mean squared error of the fake-quantised model over fixed crops (eval mode), whatever the
    run's loss is, so that the calibration logs of all runs can be compared."""
    was_training = qat.training
    qat.eval()
    loss = sum(float(pilot.weighted_mse(qat(*dec, level, prev), src).mean())
               for dec, prev, src, level in crops) / len(crops)
    qat.train(was_training)
    return loss


@torch.no_grad()
def last_point_dead(qat, batches, count: int = 4) -> int:
    """Channels of the residual stream's last point that fire (are positive) on fewer than 0.1%
    of the values of the first `count` calibration batches. The tail sees that point through a
    ReLU, so a dead channel adds nothing; the temporal run of 2026-12-19 lost 18 of its 48 by
    0.25 h and all 48 by 1.75 h, when its held-out gain reached 0.0000 dB."""
    was_training = qat.training
    qat.eval()
    fire = torch.zeros_like(qat.s_h)
    for batch in batches[:count]:
        prev = tuple(batch[4:7]) if len(batch) > 4 else None
        fire += (qat.stats_int(*batch[:4], prev)["h"][-1] > 0).float().mean((0, 2, 3))
    qat.train(was_training)
    return int((fire / count < 1e-3).sum())


def integer_runner(tables, device, chunk: int = 5):
    tt = qi.tables_to_torch(tables, device)

    def run(y, u, v, level, prev=None):
        outs = []
        for i in range(0, len(level), chunk):
            p = None if prev is None else tuple(t[i:i + chunk] for t in prev)
            outs.append(qi.int_forward_torch(tt, y[i:i + chunk], u[i:i + chunk], v[i:i + chunk],
                                             level[i:i + chunk], fp32=device.type == "cuda", prev=p))
        return tuple(torch.cat([o[j] for o in outs]) for j in range(3))
    return run


def held_out_gain(run, val, device, batch: int = 64) -> dict[str, float]:
    """Held-out gain (dB) of an integer network over the fixed crops against "off" (the
    decoded frame for a filter, the integer bilinear upscale for the upscaler), on total
    squared error (6:1:1): 10 log10(sum of off's errors / sum of the network's), over all
    crops ("all", which picks the checkpoint) and per group.

    Not the mean of per-crop dB, which the first two phase-2 runs used: some screen crops are
    lossless after H.264 (PSNR capped at 120 dB), a change of one level there costs 30-76 dB on
    that crop, and a few such crops pulled the mean below zero while total error fell in every
    group (decided by the user, 2026-12-10). "crops" is that mean with the rounding error added
    to both sides, so a lossless crop no longer rules it; it picks the checkpoint only in the last
    quarter of a `--loss db` run, which trains for it."""
    val, groups = val
    off_e, out_e = [], []
    for i in range(0, len(val[-1]), batch):
        part = tuple(t[i:i + batch] for t in val)
        dec, prev, src, level = unpack(part, device)
        dec8 = tuple(torch.round(t * 255.0).to(torch.uint8) for t in dec)
        prev8 = None if prev is None else tuple(torch.round(t * 255.0).to(torch.uint8) for t in prev)
        out = tuple(o.float().div(255.0) for o in run(*dec8, level, prev8))
        off = (tuple(bilinear2x_int(t).float().div(255.0) for t in dec8) if KIND == "up" else dec)
        off_e.append(pilot.weighted_mse(off, src).double().cpu())
        out_e.append(pilot.weighted_mse(out, src).double().cpu())
    off_e, out_e = torch.cat(off_e), torch.cat(out_e)
    result = {"all": float(10.0 * torch.log10(off_e.sum() / out_e.sum())),
              "crops": float(10.0 * torch.log10((off_e + ROUNDING) / (out_e + ROUNDING)).mean())}
    for g in GROUPS:
        m = torch.tensor([x == g for x in groups])
        if m.any():
            result[g] = float(10.0 * torch.log10(off_e[m].sum() / out_e[m].sum()))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--pairs", type=Path, help="default: D:/hybrid_pairs, upscalers C:/hybrid_scratch/pairs_v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, help="override (smoke tests only)")
    ap.add_argument("--smoke", action="store_true", help="use whichever sets are complete")
    ap.add_argument("--loss", choices=("mse", "db"), default="mse",
                    help="db: from 75%% of the hours on, when the learning rate falls, every crop counts by "
                         "its dB (trial C of docs/PLAN_more_savings.md, step 3). Not from the start: "
                         "crops that are lossless already then kill the last stream point")
    ap.add_argument("--device", default="cuda", help="cpu: tests only")
    args = ap.parse_args()
    global SMOKE, KIND, GROUPS
    SMOKE = args.smoke
    spec = MODELS[args.model]
    KIND = spec["kind"]
    GROUPS = UP_GROUPS if KIND == "up" else FILTER_GROUPS
    args.pairs = args.pairs or DEFAULT_PAIRS[KIND]
    hours = args.hours or spec["hours"]
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    if KIND == "up":
        base = UpFilter({"channels": spec["channels"], "body": 6, "tail_init_std": 0.001}).to(device)
    else:
        base = PostFilter({"unshuffle": 4, "channels": spec["channels"], "body": 6,
                           "tail_init_std": 0.001, "temporal": KIND == "temporal"}).to(device)
    qat = qi.QATFilter(base).to(device)
    params = [p for p in qat.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR)
    budget = hours * 3600
    state = {"model": args.model, "channels": spec["channels"], "hours": hours, "seconds": 0.0,
             "step": 0, "validation": [], "best": -math.inf, "calibrations": [],
             "scheduled_calibrations": 0, "scales_frozen": False, "macs_per_pixel": None,
             "calibration_schedule": CALIBRATION_SCHEDULE, "loss": args.loss}
    resume = out / "resume.pt"
    batches = calibration_batches(args.pairs, device)
    shock = shock_batches(args.pairs, device)
    if resume.is_file():
        saved = torch.load(resume, map_location=device, weights_only=False)
        qat.base.load_state_dict(saved["model"])
        qat.s_h.copy_(saved["s_h"])
        qat.s_r.copy_(saved["s_r"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        if state.get("calibration_schedule") != CALIBRATION_SCHEDULE:
            # a run started under an older schedule cannot be carried on under this one: both
            # upscaler runs (2026-12-16 and 2026-12-17) broke under theirs
            raise SystemExit(f"{resume} was saved under the old calibration schedule; start the "
                             "run again from scratch")
        if state.get("loss", "mse") != args.loss:
            raise SystemExit(f"{resume} was saved with another loss than --loss {args.loss}")
        print(f"resumed at step {state['step']}, {state['seconds'] / 3600:.2f} h", flush=True)
    else:
        with torch.no_grad():
            state["macs_per_pixel"] = qi_macs(base)
        # the float model's scales are a start (the integer path with unit scales is not);
        # then the integer path's own
        qi.calibrate(qat.eval(), batches, quantile=QUANTILE)
        info = qi.calibrate_int(qat, batches, quantile=QUANTILE)
        state["calibrations"].append({"step": 0, "seconds": 0.0,
                                      "change": info["max_change_per_pass"]})
        print(f"  step-0 scales: float model, then integer path (change per pass "
              f"x{', x'.join(f'{c:.2f}' for c in info['max_change_per_pass'])})", flush=True)
    qat.train()
    val = validation_crops(args.pairs)
    data = dataset(args.pairs, "exclude")
    # No pinned memory, few workers: on Windows each worker reserves about 2.4 GB of commit and
    # 0.4-0.6 GB of RAM. With 6 workers the run hit "paging file too small" (error 1455); with 4,
    # on 2026-12-11 the PC was down to 0.8 GB free RAM, with error 1450 in the loader and four
    # GPU errors in 13 h, so 2 now (HYBRID_WORKERS overrides it)
    workers = int(os.environ.get("HYBRID_WORKERS", "2"))

    def make_loader():
        sampler = EndlessSampler(sample_weights(data), seed=state["step"])
        return torch.utils.data.DataLoader(data, batch_size=BATCH, sampler=sampler,
                                           num_workers=workers,
                                           collate_fn=collate, drop_last=True,
                                           persistent_workers=workers > 0, pin_memory=False)

    loader = make_loader()
    print(f"{args.model}: {spec['channels']} channels, {state['macs_per_pixel']:.0f} MAC/pixel, "
          f"{len(data)} training frame items, {hours} h", flush=True)

    def save_resume() -> None:
        torch.save({"model": qat.base.state_dict(), "s_h": qat.s_h, "s_r": qat.s_r,
                    "optimizer": optimizer.state_dict(), "state": state}, resume.with_suffix(".tmp"))
        resume.with_suffix(".tmp").replace(resume)

    def validate() -> None:
        qat.eval()
        try:
            tables = qi.export_int(qat)
        except ValueError as err:
            # a requant multiplier past the integer format: measure the scales again (with
            # the floors of calibrate_int) and export once more; a second failure stops the run
            info = qi.calibrate_int(qat, batches, quantile=QUANTILE)
            state["calibrations"].append({"step": state["step"], "seconds": state["seconds"],
                                          "change": info["max_change_per_pass"],
                                          "reason": f"export failed: {err}"})
            print(f"  export failed ({err}); scales recalibrated, exporting again", flush=True)
            tables = qi.export_int(qat)
        gains = held_out_gain(integer_runner(tables, device), val, device)
        by_crops = state.get("loss_switched_at") is not None
        gain = gains["crops" if by_crops else "all"]
        dead = last_point_dead(qat, batches)
        scale = float(qat.s_h.median())
        qat.train()
        state["validation"].append({"step": state["step"], "hours": state["seconds"] / 3600,
                                    "int_gain_db": gain, "groups": gains,
                                    "score": "crops" if by_crops else "total_error", "last_point_dead": dead,
                                    "stream_scale_median": scale})
        better = gain > state["best"]
        if better:
            state["best"] = gain
            torch.save({"model": qat.base.state_dict(), "config": qat.config,
                        "s_h": qat.s_h.tolist(), "s_r": qat.s_r.tolist(), "step": state["step"],
                        "int_gain_db": gain}, out / "int_best.pt")
            save_tables(out / "int_tables.npz", tables)
        parts = ", ".join(f"{g} {v:+.4f}" for g, v in gains.items() if g != "all")
        print(f"  [held-out, integer] step {state['step']} ({state['seconds'] / 3600:.2f} h): "
              f"{gain:+.4f} dB ({parts}){'  new best' if better else ''}; last stream point "
              f"{dead}/{qat.s_h.numel()} channels dead, stream scale median {scale:.3e}", flush=True)
        write_json(out / "state.json", state)
        save_resume()

    if state.get("score") != "total_error":
        # a run saved under the old score (mean of per-crop dB): its best is not comparable,
        # so the checkpoint is chosen again from here, starting with the saved model itself
        if state["validation"]:
            print("  held-out score is now total error; scoring the saved model again", flush=True)
        state["score"] = "total_error"
        state["best"] = -math.inf
        validate()
    elif not state["validation"]:
        validate()
    tick = time.time()
    last_val = state["seconds"]
    loss_sum = torch.zeros((), device=device)
    loss_n = 0
    batches_in = iter(loader)
    while state["seconds"] < budget:
        try:
            batch = next(batches_in)
        except (OSError, RuntimeError) as err:
            # Windows can run short of system resources for a while (error 1450 in the loader's
            # pipes and shared memory stopped two attempts on 2026-12-10): wait, start the
            # loader workers again, go on. The wait is not counted as training time.
            if not system_short(err):
                raise
            state["loader_restarts"] = state.get("loader_restarts", 0) + 1
            if state["loader_restarts"] > LOADER_RESTARTS:
                raise
            print(f"  loader stopped at step {state['step']} ({err.__class__.__name__}: "
                  f"{str(err)[:80]}); restart {state['loader_restarts']} in 60 s", flush=True)
            del batches_in, loader
            time.sleep(60)
            loader = make_loader()
            batches_in = iter(loader)
            tick = time.time()
            continue
        last_part = state["seconds"] >= DECAY_AT * budget
        if last_part and args.loss == "db" and state.get("loss_switched_at") is None:
            # trial C went on from a trained filter at the learning rate that starts here. The best
            # filter so far is kept aside; the checkpoint is picked again, among the checks from here on
            validate()
            for name in ("int_best.pt", "int_tables.npz"):
                shutil.copyfile(out / name, out / name.replace("int_", "mse_", 1))
            state["best_mse"], state["best"], state["loss_switched_at"] = state["best"], -math.inf, state["step"]
            print(f"  step {state['step']}: from here on every crop counts by its dB", flush=True)
            validate()
            last_val = state["seconds"]
            tick = time.time()
        lr = LR * (0.1 if last_part else 1.0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        try:
            dec, prev, src, level = unpack(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = int_loss(qat(*dec, level, prev), src, args.loss if last_part else "mse")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        except (torch.OutOfMemoryError, RuntimeError) as err:
            # the GPU is shared with the rest of Windows: another program can take its memory
            # for a while (one run stopped on this at 0.47 h). Skip the batch, wait, go on; the
            # wait is not counted as training time.
            if "out of memory" not in str(err).lower():
                raise
            state["oom_skips"] = state.get("oom_skips", 0) + 1
            if state["oom_skips"] > 50:
                raise
            print(f"  GPU out of memory at step {state['step']} ({state['oom_skips']} so far); "
                  f"waiting 60 s", flush=True)
            del err
            optimizer.zero_grad(set_to_none=True)
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except RuntimeError:
                # the CUDA state itself can be lost (2026-12-11, 2.59 h: empty_cache failed with
                # the same error): leave, and the chain resumes from the last save
                print("  the GPU did not recover; stopping so the chain resumes from the last "
                      "save", flush=True)
                raise
            time.sleep(60)
            tick = time.time()
            continue
        loss_sum += loss.detach()
        loss_n += 1
        state["step"] += 1
        now = time.time()
        state["seconds"] += now - tick
        tick = now
        if state["step"] % 1000 == 0:
            mean = float(loss_sum) / loss_n
            if not math.isfinite(mean):
                raise RuntimeError(f"non-finite loss near step {state['step']}")
            print(f"  step {state['step']:8d}  loss {mean:.3e}  {state['seconds'] / 3600:.2f} h",
                  flush=True)
            loss_sum.zero_()
            loss_n = 0
        # the scheduled calibrations (`calibration_due`; a recalibration after a failed export is
        # logged in the same list but does not count here)
        if not state["scales_frozen"] and state["seconds"] >= CALIB_UNTIL * budget:
            state["scales_frozen"] = True
            print(f"  scales frozen at step {state['step']} ({state['seconds'] / 3600:.2f} h, "
                  f"{100 * CALIB_UNTIL:.0f}% of the run) after {state['scheduled_calibrations']} "
                  f"scheduled calibrations", flush=True)
        if calibration_due(state["step"], state["seconds"], budget):
            before = fixed_loss(qat, shock)
            info = qi.calibrate_int(qat.eval(), batches, quantile=QUANTILE)
            qat.train()
            after = fixed_loss(qat, shock)
            state["scheduled_calibrations"] += 1
            state["calibrations"].append({"step": state["step"], "seconds": state["seconds"],
                                          "change": info["max_change_per_pass"],
                                          "clipped_before": info["clipped_before"],
                                          "clipped_median": info["clipped_median"],
                                          "clipped_worst_channel": info["clipped_worst_channel"],
                                          "loss_before": before, "loss_after": after})
            wc = info["clipped_worst_channel"]
            print(f"  scales recalibrated ({state['scheduled_calibrations']}, step {state['step']}, "
                  f"{state['seconds'] / 3600:.2f} h); clipped before: typical channel "
                  f"{100 * info['clipped_median']:.3f}% (bar 1%), worst point "
                  f"{100 * info['clipped_before']:.3f}%, worst channel {100 * wc['share']:.1f}% "
                  f"({wc['point']} ch{wc['channel']}); change per pass "
                  f"x{', x'.join(f'{c:.2f}' for c in info['max_change_per_pass'])}; loss on fixed "
                  f"crops {before:.4e} -> {after:.4e} ({100 * (after / before - 1):+.1f}%)", flush=True)
            tick = time.time()
        if state["seconds"] - last_val >= VALIDATE_MINUTES * 60:
            validate()
            last_val = state["seconds"]
            tick = time.time()
    validate()
    state["done"] = True
    write_json(out / "state.json", state)
    print(f"{args.model} done: {state['step']} steps, best held-out integer gain "
          f"{state['best']:+.4f} dB", flush=True)
    return 0


def system_short(err: BaseException) -> bool:
    """Windows out of system resources or memory for the moment (errors 1450, 1455), or a
    loader worker that died of it."""
    text = str(err)
    return getattr(err, "winerror", None) in (1450, 1455) or "1450" in text or "1455" in text \
        or "Insufficient system resources" in text or "paging file" in text \
        or "DataLoader worker" in text


def qi_macs(base) -> float:
    """Multiply-adds per output luma pixel at 1080p output."""
    from nvc.hybrid.filter import count_macs
    dev = next(base.parameters()).device
    lv = torch.zeros(1, dtype=torch.long, device=dev)
    if isinstance(base, UpFilter):
        y, u = torch.zeros(1, 1, 540, 960, device=dev), torch.zeros(1, 1, 270, 480, device=dev)
        return count_macs(lambda: base(y, u, u.clone(), lv)) / (1920 * 1080)
    y, u = torch.zeros(1, 1, 1080, 1920, device=dev), torch.zeros(1, 1, 540, 960, device=dev)
    prev = (y, u, u.clone()) if base.temporal else None
    return count_macs(lambda: base(y, u, u.clone(), lv, prev)) / (1920 * 1080)


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        # after a CUDA failure the process can hang at interpreter exit (2026-12-11: the chain
        # waited on a run that had already failed), so leave at once and let the chain resume
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    raise SystemExit(code)
