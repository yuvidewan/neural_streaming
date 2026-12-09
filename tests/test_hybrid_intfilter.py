"""The integer post-filter (docs/PLAN_hybrid.md, gate H2, amendment 1a)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nvc.hybrid import intfilter as qi
from nvc.hybrid.filter import LEVELS, PostFilter, to_uint8


def test_mulshift_is_exact_when_the_result_fits_32_bits():
    rng = np.random.default_rng(0)
    a = rng.integers(-(1 << 31), 1 << 31, 20000, dtype=np.int64)
    m = rng.integers(-(1 << 14) + 1, 1 << 14, 20000, dtype=np.int64)
    k = rng.integers(0, 32, 20000, dtype=np.int64)
    a[:2000] = rng.integers(-(1 << 23), 1 << 23, 2000)          # realistic sums
    want = np.array([(int(x) * int(y)) >> int(s) for x, y, s in zip(a, m, k)], dtype=object)
    fits = np.array([-(1 << 31) <= w < (1 << 31) for w in want])
    got = qi.mulshift_np(a, m, k)
    assert fits.sum() > 5000
    assert np.array_equal(got[fits], want[fits].astype(np.int64))
    got_t = qi.mulshift_t(torch.from_numpy(a), torch.from_numpy(m), torch.from_numpy(k)).numpy()
    assert np.array_equal(got_t, got)


def small_model(seed: int = 0) -> qi.QATFilter:
    torch.manual_seed(seed)
    base = PostFilter({"unshuffle": 4, "channels": 8, "body": 2, "tail_init_std": 0.01})
    with torch.no_grad():
        base.film.weight.normal_(0, 0.1)
        for conv in [base.head, *base.body, base.tail]:
            conv.bias.normal_(0, 0.01)
    return qi.QATFilter(base).eval()


def frames(n, h, w, seed=1):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 256, (n, 1, h, w), generator=g, dtype=torch.uint8)
    u = torch.randint(0, 256, (n, 1, h // 2, w // 2), generator=g, dtype=torch.uint8)
    v = torch.randint(0, 256, (n, 1, h // 2, w // 2), generator=g, dtype=torch.uint8)
    return y, u, v


def calibrated(seed: int = 0) -> qi.QATFilter:
    qat = small_model(seed)
    y, u, v = frames(4, 64, 64, seed=seed + 7)
    level = torch.arange(4) * 3
    qi.calibrate(qat, [(y.float() / 255, u.float() / 255, v.float() / 255, level)])
    return qat


@pytest.mark.parametrize("size", [(64, 64), (38, 70), (32, 48)])
def test_numpy_and_torch_agree_bit_for_bit(size):
    qat = calibrated()
    tables = qi.export_int(qat)
    tt = qi.tables_to_torch(tables, "cpu")
    y, u, v = frames(3, *size, seed=3)
    levels = torch.tensor([0, 7, LEVELS - 1])
    ty, tu, tv = qi.int_forward_torch(tt, y, u, v, levels)
    for i, lv in enumerate(levels.tolist()):
        ny, nu, nv = qi.int_forward_numpy(tables, y[i, 0].numpy(), u[i, 0].numpy(),
                                          v[i, 0].numpy(), lv)
        assert np.array_equal(ny, ty[i, 0].numpy())
        assert np.array_equal(nu, tu[i, 0].numpy())
        assert np.array_equal(nv, tv[i, 0].numpy())


def test_integer_network_follows_the_fake_quantised_one():
    qat = calibrated()
    tt = qi.tables_to_torch(qi.export_int(qat), "cpu")
    y, u, v = frames(2, 64, 96, seed=5)
    level = torch.tensor([2, 11])
    with torch.no_grad():
        fy, fu, fv = qat(y.float() / 255, u.float() / 255, v.float() / 255, level)
    iy, iu, iv = qi.int_forward_torch(tt, y, u, v, level)
    for f, i, d in zip((fy, fu, fv), (iy, iu, iv), (y, u, v)):
        diff = (to_uint8(f).int() - i.int()).abs()
        moved = (i.int() - d.int()).abs()
        assert moved.float().mean() > 0.5                 # the filter does something
        assert diff.float().mean() < 0.05 * moved.float().mean() + 0.05
        assert diff.max() <= 3


def test_centred_head_matches_the_float_model_everywhere():
    """The head sees (pixel - 128) / 255 padded with pixel 0, so with its bias shifted it
    computes exactly what the float filter's head computes, border included."""
    torch.manual_seed(0)
    base = PostFilter({"unshuffle": 4, "channels": 8, "body": 2, "tail_init_std": 0.01})
    ref = PostFilter(base.config)
    ref.load_state_dict(base.state_dict())
    qat = qi.QATFilter(base)
    y, u, v = (t.float() / 255 for t in frames(2, 64, 96))
    level = torch.tensor([3, 9])
    with torch.no_grad():
        xc, _, _ = qat._planes(y, u, v)
        want = torch.nn.functional.conv2d(xc + qi.CENTER, ref.head.weight, ref.head.bias,
                                          padding=1)
        got = torch.nn.functional.conv2d(qi.pad_head(xc), base.head.weight, base.head.bias)
        assert torch.allclose(want, got, atol=1e-5)
        st = qat.stats(y, u, v, level)
        film = ref.film(level).view(2, ref.film_layers, 2, 8, 1, 1)
        h = torch.relu(ref._modulate(want, film, 0))
        assert torch.allclose(st["h"][0], h, atol=1e-5)


def test_unrounded_graph_is_the_float_filter():
    """With rounding switched off, QATFilter must compute exactly what PostFilter computes
    (same graph, same border handling), so fine-tuning starts from the real pilot filter."""
    torch.manual_seed(1)
    base = PostFilter({"unshuffle": 4, "channels": 8, "body": 4, "tail_init_std": 0.05})
    with torch.no_grad():
        base.film.weight.normal_(0, 0.2)
        for conv in [base.head, *base.body, base.tail]:
            conv.bias.normal_(0, 0.05)
    ref = PostFilter(base.config)
    ref.load_state_dict(base.state_dict())
    qat = qi.QATFilter(base)
    qat.quantize = False
    y, u, v = (t.float() / 255 for t in frames(2, 38, 70, seed=4))
    level = torch.tensor([0, 12])
    with torch.no_grad():
        for a, b in zip(ref(y, u, v, level), qat(y, u, v, level)):
            assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_matches_cpu():
    tables = qi.export_int(calibrated())
    y, u, v = frames(2, 64, 64, seed=9)
    level = torch.tensor([1, 13])
    cpu = qi.int_forward_torch(qi.tables_to_torch(tables, "cpu"), y, u, v, level)
    gpu = qi.int_forward_torch(qi.tables_to_torch(tables, "cuda"), y.cuda(), u.cuda(), v.cuda(),
                               level.cuda())
    for a, b in zip(cpu, gpu):
        assert torch.equal(a, b.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp32_path_is_exact_at_full_range():
    qat = calibrated()
    tables = qi.export_int(qat)
    # push the weights to their extremes so the sums reach their largest sizes
    for layer in tables["layers"].values():
        layer["w"] = np.where(layer["w"] >= 0, 127, -127).astype(np.int8)
    tt = qi.tables_to_torch(tables, "cuda")
    y, u, v = (t.cuda() for t in frames(2, 128, 192, seed=11))
    level = torch.tensor([0, 14], device="cuda")
    a = qi.int_forward_torch(tt, y, u, v, level)
    b = qi.int_forward_torch(tt, y, u, v, level, fp32=True)
    for x, z in zip(a, b):
        assert torch.equal(x, z)
