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
@pytest.mark.parametrize("shape", [(1, 6, 540, 710), (2, 6, 7, 9), (1, 6, 32, 32)])
def test_int8_conv_with_any_row_count_is_exact(shape):
    """cuBLAS refuses an int8 product whose row count is not a multiple of 32 (the upscaler's map
    step sent 383,400 rows, 2026-12-18): `_conv_i8` pads the rows, and equals the float64 path
    for the shape that failed, a small odd one, and an aligned one."""
    g = torch.Generator().manual_seed(21)
    x = torch.randint(-128, 128, shape, generator=g).cuda()
    w = torch.randint(-127, 128, (48, shape[1], 3, 3), generator=g).cuda()
    assert torch.equal(qi._conv_i8(x, w, pad=-128), qi._conv_t(x, w.double(), pad=-128))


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


# ---------------------------------------------------------------------------------------------
# phase 2 (amendments 1b and 1b-2): the temporal filter and the 2x upscaler
# ---------------------------------------------------------------------------------------------

from nvc.hybrid.filter import UpFilter, bilinear2x_int  # noqa: E402


def _randomised(base, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        base.film.weight.normal_(0, 0.1)
        for conv in [base.head, *base.body, base.tail]:
            conv.bias.normal_(0, 0.01)
    return base


def temporal_model(seed=0) -> qi.QATFilter:
    torch.manual_seed(seed)
    base = PostFilter({"unshuffle": 4, "channels": 8, "body": 2, "tail_init_std": 0.01,
                       "temporal": True})
    qat = qi.QATFilter(_randomised(base, seed)).eval()
    y, u, v = frames(4, 64, 64, seed=seed + 7)
    p = frames(4, 64, 64, seed=seed + 8)
    f = [t.float() / 255 for t in (y, u, v)]
    pf = [t.float() / 255 for t in p]
    qi.calibrate(qat, [(*f, torch.arange(4) * 3, *pf)])
    return qat


def up_model(seed=0) -> qi.QATFilter:
    torch.manual_seed(seed)
    base = UpFilter({"channels": 8, "body": 2, "tail_init_std": 0.01})
    qat = qi.QATFilter(_randomised(base, seed)).eval()
    y, u, v = frames(4, 32, 48, seed=seed + 7)
    qi.calibrate(qat, [(y.float() / 255, u.float() / 255, v.float() / 255, torch.arange(4) * 3)])
    return qat


def test_bilinear_numpy_and_torch_agree():
    g = torch.Generator().manual_seed(2)
    p = torch.randint(0, 256, (1, 1, 7, 10), generator=g)
    assert np.array_equal(qi.bilinear2x_np(p[0, 0].numpy()), bilinear2x_int(p)[0, 0].numpy())


def test_temporal_numpy_and_torch_agree_and_prev_matters():
    qat = temporal_model()
    tables = qi.export_int(qat)
    tt = qi.tables_to_torch(tables, "cpu")
    y, u, v = frames(2, 38, 70, seed=3)
    p = frames(2, 38, 70, seed=4)
    level = torch.tensor([1, 13])
    ty = qi.int_forward_torch(tt, y, u, v, level, prev=p)
    same = qi.int_forward_torch(tt, y, u, v, level)          # prev = the frame itself
    for i in range(2):
        n = qi.int_forward_numpy(tables, y[i, 0].numpy(), u[i, 0].numpy(), v[i, 0].numpy(),
                                 int(level[i]), prev=tuple(t[i, 0].numpy() for t in p))
        for a, b in zip(n, ty):
            assert np.array_equal(a, b[i, 0].numpy())
    assert any(not torch.equal(a, b) for a, b in zip(ty, same))


def test_temporal_unrounded_graph_is_the_float_filter():
    qat = temporal_model(1)
    ref = PostFilter(qat.base.config)
    ref.load_state_dict(qat.base.state_dict())
    with torch.no_grad():                    # undo the head centring for the float reference
        ref.head.bias -= qi.CENTER * ref.head.weight.sum((1, 2, 3))
    qat.quantize = False
    y, u, v = (t.float() / 255 for t in frames(2, 38, 70, seed=4))
    p = tuple(t.float() / 255 for t in frames(2, 38, 70, seed=5))
    level = torch.tensor([0, 12])
    with torch.no_grad():
        for a, b in zip(ref(y, u, v, level, prev=p), qat(y, u, v, level, prev=p)):
            assert torch.allclose(a, b, atol=1e-5)


def test_up_numpy_and_torch_agree_and_follow_fake_quant():
    qat = up_model()
    tables = qi.export_int(qat)
    tt = qi.tables_to_torch(tables, "cpu")
    y, u, v = frames(2, 32, 40, seed=3)
    level = torch.tensor([2, 11])
    iy, iu, iv = qi.int_forward_torch(tt, y, u, v, level)
    assert iy.shape[-2:] == (64, 80) and iu.shape[-2:] == (32, 40)
    for i in range(2):
        n = qi.int_forward_numpy(tables, y[i, 0].numpy(), u[i, 0].numpy(), v[i, 0].numpy(),
                                 int(level[i]))
        for a, b in zip(n, (iy, iu, iv)):
            assert np.array_equal(a, b[i, 0].numpy())
    with torch.no_grad():
        fy, fu, fv = qat(y.float() / 255, u.float() / 255, v.float() / 255, level)
    for f, i, d in zip((fy, fu, fv), (iy, iu, iv), (y, u, v)):
        base = bilinear2x_int(d)
        moved = (i.long() - base).abs()
        diff = (to_uint8(f).int() - i.int()).abs()
        assert moved.float().mean() > 0.5
        assert diff.float().mean() < 0.05 * moved.float().mean() + 0.05
        assert diff.max() <= 3


def test_up_unrounded_graph_is_the_float_upscaler():
    qat = up_model(2)
    ref = UpFilter(qat.base.config)
    ref.load_state_dict(qat.base.state_dict())
    with torch.no_grad():
        ref.head.bias -= qi.CENTER * ref.head.weight.sum((1, 2, 3))
    qat.quantize = False
    y, u, v = (t.float() / 255 for t in frames(2, 32, 40, seed=6))
    level = torch.tensor([4, 9])
    with torch.no_grad():
        for a, b in zip(ref(y, u, v, level), qat(y, u, v, level)):
            assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("make", ["filter", "temporal", "up"])
def test_int8_matmul_path_is_identical(make):
    qat = {"filter": calibrated, "temporal": temporal_model, "up": up_model}[make]()
    tt = qi.tables_to_torch(qi.export_int(qat), "cuda")
    size = (32, 40) if make == "up" else (38, 70)
    y, u, v = (t.cuda() for t in frames(3, *size, seed=12))
    prev = tuple(t.cuda() for t in frames(3, *size, seed=13)) if make == "temporal" else None
    level = torch.tensor([0, 7, 14], device="cuda")
    a = qi.int_forward_torch(tt, y, u, v, level, fp32=True, prev=prev)
    b = qi.int_forward_torch(tt, y, u, v, level, prev=prev, int8=True)
    for x, z in zip(a, b):
        assert torch.equal(x, z)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_int8_matmul_path_is_exact_at_full_range():
    tables = qi.export_int(calibrated())
    for layer in tables["layers"].values():
        layer["w"] = np.where(layer["w"] >= 0, 127, -127).astype(np.int8)
    tt = qi.tables_to_torch(tables, "cuda")
    y, u, v = (t.cuda() for t in frames(2, 128, 192, seed=11))
    level = torch.tensor([0, 14], device="cuda")
    a = qi.int_forward_torch(tt, y, u, v, level)                 # float64, exact
    b = qi.int_forward_torch(tt, y, u, v, level, int8=True)
    for x, z in zip(a, b):
        assert torch.equal(x, z)


# --------------------------------------------------------------------------------------------
# calibration on the integer path (2026-12-10 fix)
# --------------------------------------------------------------------------------------------


def _clipped_share(qat, batch):
    """Share of values past their clamp, per measuring point, on the integer path."""
    st = qat.stats_int(*batch)
    out = [float((t > ACT * qat.s_h.view(1, -1, 1, 1)).float().mean()) for t in st["h"]]
    out += [float((t > ACT * qat.s_r[i].view(1, -1, 1, 1)).float().mean())
            for i, t in enumerate(st["r"])]
    return out


ACT = qi.ACT_MAX


def _batch(seed=7):
    y, u, v = frames(4, 64, 64, seed=seed)
    return (y.float() / 255, u.float() / 255, v.float() / 255, torch.arange(4) * 3)


def test_calibrate_int_undoes_scales_far_too_small_or_large():
    batch = _batch()
    for factor in (0.01, 100.0):
        qat = calibrated()
        reference = [t.clone() for t in (qat.s_h, qat.s_r)]
        qat.s_h.mul_(factor)
        qat.s_r.mul_(factor)
        info = qi.calibrate_int(qat, [batch], passes=4)
        assert max(_clipped_share(qat, batch)) < 2e-3
        if factor < 1:                        # 100x too small: every non-zero value clipped before
            assert info["clipped_median"] > 0.3 and info["clipped_before"] > 0.3   # ReLU zeros
            assert info["clipped_worst_channel"]["share"] >= info["clipped_median"]
        else:
            assert info["clipped_median"] == 0.0
        # back near the float model's scales (this untrained model's two paths agree)
        ratio = torch.cat([(qat.s_h / reference[0]).flatten(), (qat.s_r / reference[1]).flatten()])
        assert ratio.max() < 1.5 and ratio.min() > 0.5


def test_calibrate_int_floors_a_dead_channel_relative_to_its_layer():
    qat = calibrated()
    with torch.no_grad():
        qat.base.head.weight.mul_(1000.0)     # large activations, so large layer multipliers
        qat.base.body[0].bias[3] = -1e4       # channel 3 of the block's middle ReLU never fires
    batch = _batch()
    qi.calibrate(qat, [batch])
    assert float(qat.s_r[0, 3]) == pytest.approx(1e-4)
    with pytest.raises(ValueError):
        qi.export_int(qat)                    # the fixed floor overflows the multiplier
    qi.calibrate_int(qat, [batch])
    others = torch.cat([qat.s_r[0, :3], qat.s_r[0, 4:]])
    # the median over the live channels (2026-12-17): a typical channel's headroom
    assert float(qat.s_r[0, 3]) == pytest.approx(float(others.median()), rel=1e-5)
    qi.export_int(qat)                        # now it exports (this model's gains are too
                                              # extreme for a fake-quant comparison)


def test_calibrate_int_floors_from_the_live_channels_when_most_are_dead():
    """The upscaler's first run (2026-12-17): more than half of a block's middle channels had
    stopped firing, the median scale was 0, the floor became 1e-8, a channel that came back was
    100% clipped and the next calibration grew it x356,000."""
    qat = calibrated()
    with torch.no_grad():
        qat.base.body[0].bias[:5] = -1e4      # 5 of the 8 channels never fire
    batch = _batch()
    qi.calibrate_int(qat, [batch])
    live = qat.s_r[0, 5:]
    assert float(live.min()) > 1e-6
    med = float(live.median())                # the first rule gave 1e-8 here (median of all = 0)
    assert torch.allclose(qat.s_r[0, :5], torch.full((5,), med), rtol=1e-5)


def test_calibrate_int_measures_the_last_stream_point_by_its_positive_part():
    """The tail sees the last stream point through a ReLU, so its negative values never reach
    the output. Measured by |value|, a dead channel there that drifted negative set its
    channel's one scale for the whole stream and rounded the earlier points' values away (the
    temporal run, 2026-12-19)."""
    qat = calibrated()
    batch = _batch()
    qi.calibrate_int(qat, [batch])
    with torch.no_grad():
        qat.base.body[-1].bias[3] = -1e3      # channel 3 of the last point: far below 0 everywhere
    info = qi.calibrate_int(qat, [batch])
    # by |value| its scale would be about 1e3 / 127 (~7.9)
    assert float(qat.s_h[3]) < 0.01 * 1e3 / ACT
    # and its values past -128 are not reported as clipping (the ReLU zeroes them anyway)
    assert info["clipped_worst_channel"]["share"] < 0.5
    # nothing it clips there reaches the output: the integer network still matches fake quant
    tt = qi.tables_to_torch(qi.export_int(qat), "cpu")
    y, u, v = frames(2, 64, 96, seed=5)
    level = torch.tensor([2, 11])
    with torch.no_grad():
        fq = qat(y.float() / 255, u.float() / 255, v.float() / 255, level)
    for f, i, d in zip(fq, qi.int_forward_torch(tt, y, u, v, level), (y, u, v)):
        diff = (to_uint8(f).int() - i.int()).abs()
        moved = (i.int() - d.int()).abs()
        assert moved.float().mean() > 0.5                 # the filter does something
        assert diff.float().mean() < 0.05 * moved.float().mean() + 0.05
        assert diff.max() <= 3


def test_calibrate_last_positive_ignores_the_last_points_negative_tail():
    """The float calibration (the pilot's, gate H2) pooled the last stream point by |value|,
    so its negative tail, which the tail's ReLU zeroes, set the shared stream scale
    (2026-12-21). With `last_positive` only its positive part counts; off, nothing changes."""
    batch = _batch()
    qat = calibrated()
    with torch.no_grad():
        qat.base.body[-1].bias[3] = -1e3      # channel 3 of the last point: far below 0 everywhere
    old = qi.calibrate(qat, [batch])
    assert old["last_positive"] is False
    assert float(qat.s_h[3]) > 0.5 * 1e3 / ACT              # by |value|: about 1e3 / 127
    new = qi.calibrate(qat, [batch], last_positive=True)
    assert new["last_positive"] is True
    assert float(qat.s_h[3]) < 0.01 * 1e3 / ACT
    # the other channels keep scales of the same size, and the integer network still follows
    # fake quantisation
    others = [i for i in range(qat.s_h.numel()) if i != 3]
    assert max(new["s_h"][i] for i in others) <= max(old["s_h"][i] for i in others) + 1e-9
    tt = qi.tables_to_torch(qi.export_int(qat), "cpu")
    y, u, v = frames(2, 64, 96, seed=5)
    level = torch.tensor([2, 11])
    with torch.no_grad():
        fq = qat(y.float() / 255, u.float() / 255, v.float() / 255, level)
    for f, i, d in zip(fq, qi.int_forward_torch(tt, y, u, v, level), (y, u, v)):
        diff = (to_uint8(f).int() - i.int()).abs()
        moved = (i.int() - d.int()).abs()
        assert moved.float().mean() > 0.5
        assert diff.float().mean() < 0.05 * moved.float().mean() + 0.05
        assert diff.max() <= 3


def test_calibrate_int_gives_a_quiet_channel_the_typical_scale():
    """A channel far below its tensor's typical scale (here 1e-4 of it) gets the median, so a
    channel that comes back to life is not 100% clipped until the next calibration."""
    qat = calibrated()
    batch = _batch()
    qi.calibrate_int(qat, [batch])
    b = qat.base
    with torch.no_grad():
        b.body[0].weight[2].mul_(1e-4)           # channel 2 of the block's middle: nearly silent
        b.body[0].bias[2] = 0.0
        film = b.film.weight.view(LEVELS, b.film_layers, 2, -1)
        film[:, 1, 1, 2] = 0.0                   # and no per-level shift keeping it alive
    qi.calibrate_int(qat, [batch])
    others = torch.cat([qat.s_r[0, :2], qat.s_r[0, 3:]])
    assert float(qat.s_r[0, 2]) == pytest.approx(float(others.median()), rel=1e-5)
    assert float(others.min()) >= 0.01 * float(others.median())   # live channels keep their own


def test_integer_network_follows_fake_quant_after_calibrate_int():
    qat = calibrated()
    qi.calibrate_int(qat, [_batch()])
    tt = qi.tables_to_torch(qi.export_int(qat), "cpu")
    y, u, v = frames(2, 64, 96, seed=5)
    level = torch.tensor([2, 11])
    with torch.no_grad():
        fy, fu, fv = qat(y.float() / 255, u.float() / 255, v.float() / 255, level)
    iy, iu, iv = qi.int_forward_torch(tt, y, u, v, level)
    for f, i, d in zip((fy, fu, fv), (iy, iu, iv), (y, u, v)):
        diff = (to_uint8(f).int() - i.int()).abs()
        moved = (i.int() - d.int()).abs()
        assert moved.float().mean() > 0.5
        assert diff.float().mean() < 0.05 * moved.float().mean() + 0.05
        assert diff.max() <= 3


def test_learned_scales_train_stay_in_their_spread_and_export_exactly():
    """Learned step sizes (decision of 2026-12-16): the log scales get gradients, an optimiser
    step moves them, `sync_scales` keeps them within the spread and copies them to the buffers
    that `export_int` reads, and the exported network is still exact and follows fake quant."""
    qat = calibrated()
    s_h0, s_r0 = qat.s_h.clone(), qat.s_r.clone()
    qat.learn_scales(spread=2.0)
    qat.train()
    opt = torch.optim.Adam([qat.log_s_h, qat.log_s_r], lr=0.5)    # large: hit the spread limit
    y, u, v = frames(2, 32, 32, seed=5)
    src = [t.float() / 255 for t in frames(2, 32, 32, seed=6)]
    level = torch.tensor([2, 9])
    for _ in range(5):
        opt.zero_grad()
        out = qat(y.float() / 255, u.float() / 255, v.float() / 255, level)
        sum(((o - s) ** 2).mean() for o, s in zip(out, src)).backward()
        assert qat.log_s_h.grad is not None and qat.log_s_h.grad.abs().sum() > 0
        assert qat.log_s_r.grad.abs().sum() > 0
        opt.step()
        qat.sync_scales()
    ratio_h, ratio_r = qat.s_h / s_h0, qat.s_r / s_r0
    assert not torch.allclose(qat.s_h, s_h0)
    assert ratio_h.min() >= 0.5 - 1e-5 and ratio_h.max() <= 2.0 + 1e-5
    assert ratio_r.min() >= 0.5 - 1e-5 and ratio_r.max() <= 2.0 + 1e-5
    assert torch.allclose(qat.s_h, qat.log_s_h.exp())
    qat.eval()
    tables = qi.export_int(qat)
    assert np.allclose(tables["scales"]["s_h"], qat.s_h.double().numpy())
    tt = qi.tables_to_torch(tables, "cpu")
    yy, uu, vv = frames(2, 48, 64, seed=8)
    lv = torch.tensor([0, LEVELS - 1])
    got = qi.int_forward_torch(tt, yy, uu, vv, lv)
    for n in range(2):
        ref = qi.int_forward_numpy(tables, yy[n, 0].numpy(), uu[n, 0].numpy(), vv[n, 0].numpy(), int(lv[n]))
        for r, g in zip(ref, got):
            assert np.array_equal(r, g[n, 0].numpy())
    with torch.no_grad():
        fake = qat(yy.float() / 255, uu.float() / 255, vv.float() / 255, lv)
    for f, g in zip(fake, got):
        assert (to_uint8(f).int() - g.int()).abs().max() <= 1
