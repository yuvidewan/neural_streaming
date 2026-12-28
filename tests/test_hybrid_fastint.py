"""The sender's fast exact integer filter (src/nvc/hybrid/fastint.py) against the reference."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nvc.hybrid import fastint
from nvc.hybrid import intfilter as qi
from nvc.hybrid.filter import PostFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

KEPT = {"s3_c": Path("C:/hybrid_scratch/s3_c/int_tables.npz"),
        "pilot_fix": Path("C:/hybrid_scratch/h2_fix/int_tables.npz"),
        "full_fix": Path("C:/hybrid_scratch/v2_full_fix/int_tables.npz"),
        "pilot": Path("C:/hybrid_scratch/h2_int/int_tables.npz"),
        "full": Path("C:/hybrid_scratch/v2_full/int_tables.npz"),
        "light_fix": Path("C:/hybrid_scratch/v2_light_fix/int_tables.npz"),
        "light": Path("C:/hybrid_scratch/v2_light/int_tables.npz")}


def small_tables(seed=0, channels=8):
    torch.manual_seed(seed)
    base = PostFilter({"unshuffle": 4, "channels": channels, "body": 2, "tail_init_std": 0.01})
    with torch.no_grad():
        base.film.weight.normal_(0, 0.1)
        for conv in [base.head, *base.body, base.tail]:
            conv.bias.normal_(0, 0.01)
    qat = qi.QATFilter(base).eval()
    g = torch.Generator().manual_seed(seed + 7)
    y = torch.randint(0, 256, (4, 1, 64, 64), generator=g).float() / 255
    u = torch.randint(0, 256, (4, 1, 32, 32), generator=g).float() / 255
    qi.calibrate(qat, [(y, u, u.clone(), torch.arange(4) * 3)])
    return qi.export_int(qat)


def frame(h, w, seed):
    rng = np.random.default_rng(seed)
    smooth = lambda a: np.clip(a, 0, 255).astype(np.uint8)  # noqa: E731
    y = smooth(rng.normal(128, 60, (h, w)))
    u = smooth(rng.normal(128, 30, (h // 2, w // 2)))
    v = smooth(rng.normal(128, 30, (h // 2, w // 2)))
    return y, u, v


def check(tables, sizes=((64, 96), (38, 70)), levels=(0, 7, 14)):
    fast = fastint.FastInt(tables, "cpu")
    for k, (h, w) in enumerate(sizes):
        y, u, v = frame(h, w, k)
        t = [torch.from_numpy(p)[None, None].expand(len(levels), -1, -1, -1) for p in (y, u, v)]
        got = fast.forward(*t, torch.tensor(levels))
        for i, lv in enumerate(levels):
            ref = qi.int_forward_numpy(tables, y, u, v, lv)
            for a, b in zip(got, ref):
                assert np.array_equal(a[i, 0].numpy(), b)
    return fast


def test_small_models_match_the_reference():
    for seed in range(3):
        fast = check(small_tables(seed))
        assert all(fast.short.values()) and not any(fast.wrap.values())


def test_a_layer_that_wraps_stays_exact():
    """k = 0 and M = 9000: sum * M passes 2^31, so the player's 32-bit arithmetic wraps; the
    short form with the bitwise wrap must give the same numbers."""
    bad = copy.deepcopy(small_tables(1))
    mid = bad["layers"]["body0"]
    mid["C"] = np.full_like(np.asarray(mid["C"]), 1 << 20)       # the block's middle saturates at 127
    layer = bad["layers"]["body1"]
    layer["w"] = np.full_like(np.asarray(layer["w"]), 127)        # sums near 9 * 8 * 127 * 127
    layer["k"] = np.zeros_like(np.asarray(layer["k"]))
    layer["M"] = np.full_like(np.asarray(layer["M"]), 9000)
    fast = check(bad)
    assert fast.short["body1"] and fast.wrap["body1"] and not fast.wrap["head"]
    # the wrap is really exercised: without it the output would differ
    y, u, v = frame(64, 96, 0)
    t = [torch.from_numpy(p)[None, None] for p in (y, u, v)]
    fast.wrap["body1"] = False
    plain = fast.forward(*t, torch.tensor([7]))
    ref = qi.int_forward_numpy(bad, y, u, v, 7)
    assert any(not np.array_equal(a[0, 0].numpy(), b) for a, b in zip(plain, ref))


def test_outside_the_preconditions_the_emulation_is_used():
    bad = copy.deepcopy(small_tables(2))
    layer = bad["layers"]["body0"]
    layer["M"] = np.where(np.asarray(layer["M"]) >= 0, 20000, -20000)   # |M| >= 2^14
    fast = check(bad)
    assert not fast.short["body0"] and fast.short["body1"]


@pytest.mark.parametrize("model", list(KEPT))
def test_kept_models_match_the_reference(model):
    if not KEPT[model].is_file():
        pytest.skip("tables not on this machine")
    from hybrid import load_tables
    tables = load_tables(KEPT[model])
    fast = check(tables, sizes=((48, 64),), levels=(0, 5, 10, 14))
    assert all(fast.short.values())                # every layer takes the short form
