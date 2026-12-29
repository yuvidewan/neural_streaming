"""Train the final test's published baseline: our rebuild of Hu et al.'s small post-processor
(src/nvc/hybrid/rebuilt.py; docs/PLAN_hybrid.md, amendment 1c part 2, section 4).

    python scripts/hybrid_rebuilt.py --size full --out C:/hybrid_scratch/rebuilt_full
    python scripts/hybrid_rebuilt.py --size half --out C:/hybrid_scratch/rebuilt_half

full: frames coded at full size, the pilot's pairs (DAVIS, Vimeo-90K chunks 4 and 5), which our camera
filter learned from. half: frames coded at half size and enlarged bilinearly, our upscaler's pairs with their
shares. The pilot's recipe: squared error weighted 6:1:1, Adam 5e-4, a tenth of it in the last quarter, 32 crops
of 256, seed 0. A block is 4 hours. If the held-out gain rose by more than 0.005 dB in the last hour, a second
block of 4 hours follows with the same learning-rate shape. The best held-out checkpoint counts. Resumes.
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
import hybrid_v2_train as v2  # noqa: E402
from nvc.hybrid import pairs as hp  # noqa: E402
from nvc.hybrid.filter import bilinear2x_int, to_uint8  # noqa: E402
from nvc.hybrid.rebuilt import RebuiltPostProcessor  # noqa: E402

SETS = {"full": (Path("C:/hybrid_scratch/pairs"), ["davis", "vimeo4", "vimeo5"]), "half": (Path("C:/hybrid_scratch/pairs_v2"), None)}
LR, BATCH, CROP, BLOCK_HOURS, DECAY_AT = 5e-4, 32, 256, 4.0, 0.75
STILL_RISING_DB, LAST_HOUR, CHECK_MINUTES, MAX_BLOCKS = 0.005, 1.0, 15, 2


def dataset(size: str, root: Path, names: list[str] | None, holdout: str):
    if size == "half":
        v2.KIND, v2.GROUPS = "up", v2.UP_GROUPS
        return hp.UpPairDataset(root, names or v2.sets_all(root), CROP, holdout=holdout)
    return hp.PairDataset(root, names, CROP, holdout=holdout)


def weights(size: str, data) -> torch.Tensor:
    return v2.sample_weights(data) if size == "half" else torch.ones(len(data), dtype=torch.double)


def unpack(size: str, batch, device):
    """(what the network gets, the source), planes in [0, 1]"""
    if size == "half":
        ys, yd, cs, cd = (t.to(device, non_blocking=True) for t in batch[:4])
        dec = tuple(bilinear2x_int(t).float().div(255.0) for t in (yd, cd[:, :1], cd[:, 1:]))
        cs = cs.float().div(255.0)
        return dec, (ys.float().div(255.0), cs[:, :1], cs[:, 1:])
    src, dec = pilot.split_batch(batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True))
    return dec, src


def held_out(size: str, root: Path, names: list[str] | None, count: int = v2.VALIDATION_CROPS):
    data = dataset(size, root, names, "only")
    gen = torch.Generator().manual_seed(20261229)
    picks = torch.multinomial(weights(size, data), min(count, len(data)), replacement=False, generator=gen)
    state = random.getstate()
    random.seed(20261229)
    items = [data[int(i)] for i in picks]
    random.setstate(state)
    return v2.collate(items)


@torch.no_grad()
def gain_db(model, size: str, val, device) -> float:
    """Total squared error (6:1:1) of the held-out crops against the network left out, 8-bit output."""
    model.eval()
    off = out = 0.0
    for i in range(0, len(val[0]), 64):
        dec, src = unpack(size, tuple(t[i:i + 64] for t in val), device)
        pic = tuple(to_uint8(p).float().div(255.0) for p in model(*dec))
        off += float(pilot.weighted_mse(dec, src).double().sum())
        out += float(pilot.weighted_mse(pic, src).double().sum())
    model.train()
    return 10.0 * math.log10(off / out)


def still_rising(checks: list[dict], end_hours: float) -> bool:
    """Did the best held-out gain rise by more than 0.005 dB in the hour before `end_hours`?"""
    before = [c["gain_db"] for c in checks if c["hours"] <= end_hours - LAST_HOUR]
    return max(c["gain_db"] for c in checks) - max(before) > STILL_RISING_DB


def learning_rate(hours: float, block: float) -> float:
    return LR * (0.1 if (hours % block) / block >= DECAY_AT else 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", choices=("full", "half"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pairs", type=Path, help="tests only")
    ap.add_argument("--sets", nargs="+", help="tests only")
    ap.add_argument("--block-hours", type=float, default=BLOCK_HOURS, help="tests only")
    ap.add_argument("--device", default="cuda", help="tests only")
    args = ap.parse_args()
    device, out, block = torch.device(args.device), args.out, args.block_hours
    root, names = args.pairs or SETS[args.size][0], args.sets or SETS[args.size][1]
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0), random.seed(0), np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    model = RebuiltPostProcessor().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    state = {"size": args.size, "parameters": sum(p.numel() for p in model.parameters()), "seconds": 0.0, "step": 0, "blocks": 1,
             "best": -math.inf, "checks": [], "restarts": 0, "done": False}
    resume = out / "resume.pt"
    if resume.is_file():
        saved = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"]), optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        print(f"resumed at step {state['step']}, {state['seconds'] / 3600:.2f} h", flush=True)
    if state["done"]:
        print("finished already", flush=True)
        return 0
    val, data = held_out(args.size, root, names), dataset(args.size, root, names, "exclude")
    share = weights(args.size, data)

    def batches():
        sampler = v2.EndlessSampler(share, seed=state["step"] + state["restarts"])
        return iter(torch.utils.data.DataLoader(data, batch_size=BATCH, sampler=sampler, num_workers=args.workers, collate_fn=v2.collate,
                                                drop_last=True, persistent_workers=args.workers > 0))

    def check() -> None:
        gain = gain_db(model, args.size, val, device)
        state["checks"].append({"step": state["step"], "hours": state["seconds"] / 3600, "gain_db": gain})
        best = gain > state["best"]
        if best:
            state["best"] = gain
            torch.save({"model": model.state_dict(), "size": args.size, "step": state["step"], "gain_db": gain}, out / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, resume.with_suffix(".tmp"))
        resume.with_suffix(".tmp").replace(resume)
        (out / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        print(f"  [held-out] step {state['step']} ({state['seconds'] / 3600:.2f} h): {gain:+.4f} dB{'  new best' if best else ''}", flush=True)

    print(f"rebuilt network, {args.size} size: {state['parameters']} parameters, {len(data)} training frames, {len(val[0])} held-out crops, "
          f"blocks of {block:g} h", flush=True)
    if not state["checks"]:
        check()
    feed, tick, last, loss_sum, n = batches(), time.time(), state["seconds"], torch.zeros((), device=device), 0
    while True:
        if state["seconds"] >= state["blocks"] * block * 3600:
            if state["checks"][-1]["step"] != state["step"]:
                check()
            if state["blocks"] == MAX_BLOCKS or not still_rising(state["checks"], state["blocks"] * block):
                break
            state["blocks"] += 1
            print(f"  still rising in the last hour: block {state['blocks']} starts", flush=True)
            last, tick = state["seconds"], time.time()
        try:
            batch = next(feed)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(state["seconds"] / 3600, block)
            dec, src = unpack(args.size, batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = pilot.weighted_mse(model(*dec), src).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        except (OSError, RuntimeError) as e:       # Windows or the graphics card short of memory for a while: wait, go on
            if not (v2.system_short(e) or "out of memory" in str(e).lower()) or state["restarts"] >= v2.LOADER_RESTARTS:
                raise
            state["restarts"] += 1
            print(f"  stopped at step {state['step']} ({str(e)[:80]}); restart {state['restarts']} in 60 s", flush=True)
            feed = None
            time.sleep(60)
            feed, tick = batches(), time.time()
            continue
        loss_sum += loss.detach()
        n += 1
        state["step"] += 1
        now = time.time()
        state["seconds"], tick = state["seconds"] + now - tick, now
        if state["step"] % 2000 == 0:
            mean = float(loss_sum) / n
            if not math.isfinite(mean):
                raise RuntimeError(f"the loss is not a number near step {state['step']}")
            print(f"  step {state['step']:8d}  loss {mean:.3e}  {state['seconds'] / 3600:.2f} h", flush=True)
            loss_sum.zero_()
            n = 0
        if state["seconds"] - last >= CHECK_MINUTES * 60:
            check()
            last, tick = state["seconds"], time.time()
    state["done"] = True
    check()
    print(f"rebuilt network, {args.size} size, done: {state['step']} steps, {state['blocks']} block(s), best held-out gain {state['best']:+.4f} dB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
