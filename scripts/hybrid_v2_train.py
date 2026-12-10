"""Phase-2 filter training (docs/PLAN_hybrid.md, amendment 1b and its addenda).

Integer-aware from step 0: the model is a `QATFilter` (fake quantisation exactly as in the H2
fine-tune) on a freshly initialised `PostFilter`. Activation scales are calibrated per channel
(quantile 0.9999) on fixed training crops (seed 7) at step 0 and at every 5% of the run until
50%, then frozen. Adam 5e-4, x0.1 at 75% of the hours, batch 32, crops of 256, seed 0, gradient
clipping at 1. The checkpoint is the best on held-out crops scored every 15 minutes by the exact
integer reference. Batches draw 70% camera, 15% screen and 15% animation frames (addendum).
The run resumes from its last 15-minute save after a stop.

    python scripts/hybrid_v2_train.py --model full --out C:/hybrid_scratch/v2_full
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_pilot as pilot  # noqa: E402
from hybrid import crops_gain, int_runner, save_tables, write_json  # noqa: E402
from nvc.hybrid import intfilter as qi  # noqa: E402
from nvc.hybrid import pairs as hp  # noqa: E402
from nvc.hybrid.filter import PostFilter  # noqa: E402

MODELS = {"full": {"channels": 48, "hours": 12.0}, "light": {"channels": 32, "hours": 8.0}}
GROUPS = {"camera": (["davis_v2", "vimeo4_v2", "vimeo5_v2", "davis360_v2"], 0.70),
          "screen": (["screen_v2"], 0.15),
          "animation": (["anim_v2", "anim_half_v2"], 0.15)}
LR, DECAY_AT, BATCH, CROP, QUANTILE = 5e-4, 0.75, 32, 256, 0.9999
CALIB_EVERY, CALIB_UNTIL = 0.05, 0.50
VALIDATE_MINUTES = 15
VALIDATION_CROPS = 1024


SMOKE = False      # --smoke: train on whichever sets are complete (never for a real run)


def sets_all(root: Path = Path("D:/hybrid_pairs")) -> list[str]:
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


def validation_crops(root: Path) -> tuple:
    """Fixed held-out crops, in the same group shares, from a fixed seed."""
    held = hp.PairDataset(root, sets_all(root), CROP, holdout="only")
    weights = sample_weights(held)
    gen = torch.Generator().manual_seed(20261210)
    picks = torch.multinomial(weights, VALIDATION_CROPS, replacement=False, generator=gen)
    state = random.getstate()
    random.seed(20261210)
    items = [held[int(i)] for i in picks]
    random.setstate(state)
    return (torch.stack([i[0] for i in items]), torch.stack([i[1] for i in items]),
            torch.tensor([i[2] for i in items]))


def calibration_batches(root: Path, device, count: int = 16, seed: int = 7) -> list:
    data = hp.PairDataset(root, sets_all(root), CROP, holdout="exclude")
    weights = sample_weights(data)
    gen = torch.Generator().manual_seed(seed)
    state = random.getstate()
    random.seed(seed)
    out = []
    for _ in range(count):
        items = [data[int(i)] for i in torch.multinomial(weights, BATCH, generator=gen)]
        luma = torch.stack([i[0] for i in items]).to(device)
        chroma = torch.stack([i[1] for i in items]).to(device)
        level = torch.tensor([i[2] for i in items], device=device)
        _, dec = pilot.split_batch(luma, chroma)
        out.append((*dec, level))
    random.setstate(state)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--pairs", type=Path, default=Path("D:/hybrid_pairs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, help="override (smoke tests only)")
    ap.add_argument("--smoke", action="store_true", help="use whichever sets are complete")
    args = ap.parse_args()
    global SMOKE
    SMOKE = args.smoke
    spec = MODELS[args.model]
    hours = args.hours or spec["hours"]
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    base = PostFilter({"unshuffle": 4, "channels": spec["channels"], "body": 6,
                       "tail_init_std": 0.001}).to(device)
    qat = qi.QATFilter(base).to(device)
    params = [p for p in qat.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR)
    budget = hours * 3600
    calib_at = [k * CALIB_EVERY * budget for k in range(1, int(CALIB_UNTIL / CALIB_EVERY) + 1)]
    state = {"model": args.model, "channels": spec["channels"], "hours": hours, "seconds": 0.0,
             "step": 0, "validation": [], "best": -math.inf, "calibrations": [],
             "macs_per_pixel": None}
    resume = out / "resume.pt"
    batches = calibration_batches(args.pairs, device)
    if resume.is_file():
        saved = torch.load(resume, map_location=device, weights_only=False)
        qat.base.load_state_dict(saved["model"])
        qat.s_h.copy_(saved["s_h"])
        qat.s_r.copy_(saved["s_r"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        print(f"resumed at step {state['step']}, {state['seconds'] / 3600:.2f} h", flush=True)
    else:
        with torch.no_grad():
            state["macs_per_pixel"] = qi_macs(base)
        qi.calibrate(qat.eval(), batches, quantile=QUANTILE)
        state["calibrations"].append({"step": 0, "seconds": 0.0})
    qat.train()
    val = validation_crops(args.pairs)
    data = hp.PairDataset(args.pairs, sets_all(args.pairs), CROP, holdout="exclude")
    sampler = EndlessSampler(sample_weights(data), seed=state["step"])
    loader = torch.utils.data.DataLoader(data, batch_size=BATCH, sampler=sampler, num_workers=6,
                                         drop_last=True, persistent_workers=True, pin_memory=True)
    print(f"{args.model}: {spec['channels']} channels, {state['macs_per_pixel']:.0f} MAC/pixel, "
          f"{len(data)} training frame items, {hours} h", flush=True)

    def save_resume() -> None:
        torch.save({"model": qat.base.state_dict(), "s_h": qat.s_h, "s_r": qat.s_r,
                    "optimizer": optimizer.state_dict(), "state": state}, resume.with_suffix(".tmp"))
        resume.with_suffix(".tmp").replace(resume)

    def validate() -> None:
        qat.eval()
        tables = qi.export_int(qat)
        gain = crops_gain(int_runner(tables, device), val, device)
        qat.train()
        state["validation"].append({"step": state["step"], "hours": state["seconds"] / 3600,
                                    "int_gain_db": gain})
        better = gain > state["best"]
        if better:
            state["best"] = gain
            torch.save({"model": qat.base.state_dict(), "config": qat.config,
                        "s_h": qat.s_h.tolist(), "s_r": qat.s_r.tolist(), "step": state["step"],
                        "int_gain_db": gain}, out / "int_best.pt")
            save_tables(out / "int_tables.npz", tables)
        print(f"  [held-out, integer] step {state['step']} ({state['seconds'] / 3600:.2f} h): "
              f"{gain:+.4f} dB{'  new best' if better else ''}", flush=True)
        write_json(out / "state.json", state)
        save_resume()

    if not state["validation"]:
        validate()
    tick = time.time()
    last_val = state["seconds"]
    loss_sum = torch.zeros((), device=device)
    loss_n = 0
    for luma, chroma, level in loader:
        if state["seconds"] >= budget:
            break
        lr = LR * (0.1 if state["seconds"] >= DECAY_AT * budget else 1.0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        luma, chroma = luma.to(device, non_blocking=True), chroma.to(device, non_blocking=True)
        src, dec = pilot.split_batch(luma, chroma)
        optimizer.zero_grad(set_to_none=True)
        loss = pilot.weighted_mse(qat(*dec, level.to(device, non_blocking=True)), src).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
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
        if calib_at and len(state["calibrations"]) <= len(calib_at) \
                and state["seconds"] >= calib_at[len(state["calibrations"]) - 1]:
            qi.calibrate(qat.eval(), batches, quantile=QUANTILE)
            qat.train()
            state["calibrations"].append({"step": state["step"], "seconds": state["seconds"]})
            print(f"  scales recalibrated ({len(state['calibrations']) - 1} of {len(calib_at)})",
                  flush=True)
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


def qi_macs(base: PostFilter) -> float:
    from nvc.hybrid.filter import macs_per_pixel
    return float(macs_per_pixel(base))


if __name__ == "__main__":
    raise SystemExit(main())
