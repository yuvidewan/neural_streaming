"""The corrected last layer and the split filter (docs/PLAN_more_savings.md, step 2a)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nvc.hybrid import correction as co
from nvc.hybrid import fastint
from nvc.hybrid import intfilter as qi
from nvc.hybrid.splitfilter import SplitFilter

sys.path.insert(0, str(Path(__file__).parent))
from test_hybrid_fastint import KEPT, frame, small_tables  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def tensors(planes, device="cpu"):
    return [torch.from_numpy(p)[None, None].to(device) for p in planes]


def some_correction(rng, features, size=6):
    q = rng.integers(-size, size + 1, (features + 1, 24))
    q[rng.random(q.shape) < 0.7] = 0
    return q


def split_matches(tables, device, sizes=((64, 96), (38, 70)), levels=(0, 7, 14), tail=None):
    sf = SplitFilter(tables, device)
    fixed = tables if tail is None else {**tables, "layers": {**tables["layers"], "tail": tail}}
    layer = None if tail is None else sf.prepare(tail, tables["config"]["channels"])
    for k, (h, w) in enumerate(sizes):
        yuv = frame(h, w, k)
        out, _ = sf.tail(*sf.body(*tensors(yuv, device), list(levels)), layer)
        got = sf.shuffled(out, h, w)
        for i, lv in enumerate(levels):
            for a, b in zip(got, qi.int_forward_numpy(fixed, *yuv, lv)):
                assert np.array_equal(a[i, 0].cpu().numpy(), b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(3))
def test_split_filter_equals_the_reference(device, seed):
    split_matches(small_tables(seed), device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["s3_c", "pilot_fix", "full_fix", "light_fix", "light"])
def test_split_filter_equals_the_reference_on_the_shipped_filters(device, name):
    if not KEPT[name].is_file():
        pytest.skip("the shipped filter's tables are not on this machine")
    from hybrid import load_tables
    split_matches(load_tables(KEPT[name]), device, sizes=((136, 240),), levels=(1, 13))


def test_split_filter_where_the_32_bit_wrap_happens():
    tables = small_tables(1)
    layer = tables["layers"]["body0"]
    layer["M"], layer["k"] = np.full_like(layer["M"], 16000), np.full_like(layer["k"], 0)
    assert not fastint.never_wraps(layer, 8)
    split_matches(tables, "cpu")


def test_transform_is_orthonormal_and_starts_with_the_mean():
    assert np.allclose(co.T @ co.T.T, np.eye(24))
    for first, s in ((0, co.PLANES[0]), (16, co.PLANES[1]), (20, co.PLANES[2])):
        assert (co.H[first, s] == 1).all() and (np.abs(co.H[first]).sum() == s.stop - s.start)


def test_coding_round_trip_and_no_waste():
    rng = np.random.default_rng(0)
    for features, density in ((48, 0.0), (48, 0.02), (32, 0.3), (48, 1.0), (8, 0.5)):
        for _ in range(12):
            q = np.round(rng.normal(0, 3, (features + 1, 24)) * (rng.random((features + 1, 24)) < density))
            q = np.clip(q, -co.MAX_Q, co.MAX_Q).astype(np.int64)
            q[0, 0] = rng.choice([0, 127, -127])
            data = co.encode(q, 5)
            back, step = co.decode(data, features)
            assert step == 5 and np.array_equal(back, q)
    assert len(co.encode(np.zeros((49, 24), dtype=np.int64), 0)) <= 5


def test_damaged_corrections_never_hang_or_crash():
    rng = np.random.default_rng(1)
    good = co.encode(some_correction(rng, 48), 4)
    bad = 0
    for k in range(600):
        data = bytearray(good if k % 2 else rng.integers(0, 256, rng.integers(0, 60), dtype=np.uint8).tobytes())
        for _ in range(k % 4):
            if data:
                data[rng.integers(len(data))] ^= 1 << rng.integers(8)
        try:
            q, step = co.decode(bytes(data[:rng.integers(len(data) + 1)] if k % 5 == 0 else data), 48)
        except ValueError:
            bad += 1
            continue
        assert np.abs(q).max() <= co.MAX_Q and 0 <= step < len(co.STEPS)
    assert bad
    with pytest.raises(ValueError):
        co.decode(good, 32)                                  # made for the 48-channel filter


@pytest.mark.parametrize("seed", range(4))
def test_folded_layer_is_the_layer_plus_the_correction(seed):
    rng = np.random.default_rng(seed)
    tables = small_tables(seed)
    tail, units = tables["layers"]["tail"], co.units_from_rms(rng.uniform(5, 40, 8))
    q, step = some_correction(rng, 8, 2), 3
    new = co.fold(tail, q, step, units)
    assert new["w"].dtype == np.int8 and fastint.preconditions(new, 8) and new["k"].min() >= 0
    real = [np.asarray(t["w"], dtype=float) * (t["M"] / np.exp2(t["k"]))[:, None, None, None] for t in (tail, new)]
    added, d = real[1] - real[0], co.matrix(q, step, units) * (1 << qi.FRAC)
    unit = np.abs(real[1]).max((1, 2, 3)) / 127               # one step of the 8-bit weights
    assert (np.abs(added[:, :, 1, 1] - d[:-1].T) <= 1.01 * unit[:, None]).all()
    rest = added.copy()
    rest[:, :, 1, 1] = 0
    assert (np.abs(rest) <= 1.01 * unit[:, None, None, None]).all()
    assert np.allclose(new["C"] - np.asarray(tail["C"]), d[-1], atol=0.51)
    split_matches(tables, "cpu", tail=new)


def test_zero_correction_changes_nothing():
    tail = small_tables(0)["layers"]["tail"]
    new = co.fold(tail, np.zeros((9, 24), dtype=np.int64), 0, np.full(9, 1024))
    for key in ("w", "M", "k", "C"):
        assert np.array_equal(new[key], tail[key])


def test_solver_finds_a_planted_correction_and_stays_silent_on_noise():
    rng = np.random.default_rng(3)
    units = co.units_from_rms(np.full(16, 20.0))
    truth = np.zeros((17, 24), dtype=np.int64)
    truth[[2, 9, 16], [0, 5, 16]] = [7, -5, 4]
    d = co.matrix(truth, 4, units)
    a = np.concatenate([np.abs(rng.normal(0, 20, (16, 40000))), np.ones((1, 40000))])
    noise = rng.normal(0, 2.0, (24, 40000))
    for planted in (True, False):
        r = noise + (d.T @ a if planted else 0)
        st = co.Stats(16, 50)
        st.add(a @ a.T, a @ r.T, (r * r).sum(1), a.shape[1])
        found = co.solve(st, units, bits_per_db=20000 if planted else 200)
        if not planted:
            assert found is None
            continue
        q, step, data = found
        assert np.array_equal(co.decode(data, 16)[0], q)
        assert co.gain_db(st, co.matrix(q, step, units)) > 0.95 * co.gain_db(st, d)


def test_stats_fade_with_the_half_life():
    st = co.Stats(8, 10)
    st.add(np.ones((9, 9)), np.ones((9, 24)), np.ones(24), 100)
    for _ in range(10):
        st.add(np.zeros((9, 9)), np.zeros((9, 24)), np.zeros(24), 0)
    assert np.isclose(st.g[0, 0], 0.5) and np.isclose(st.n, 50)


def test_message_carries_the_level_the_number_and_the_correction():
    from nvc.hybrid import sei
    rng = np.random.default_rng(5)
    data = co.encode(some_correction(rng, 48), 3)
    for payload in (b"", data):
        nal = co.message(9, 7, 0x00000102, 3, payload)
        assert nal.startswith(sei.START + b"\x06") and b"\x00\x00\x00" not in nal[4:]
        body = sei._unescape(nal[5:])
        size, i = 0, 1
        while body[i] == 255:
            size, i = size + 255, i + 1
        size, i = size + body[i], i + 1
        got = body[i:i + size]
        assert body[0] == 5 and body[i + size:] == b"\x80" and got[:16] == sei.UUID
        assert got[16] == 9 << 4 | 7 and got[17:21] == b"\x00\x00\x01\x02" and got[21] == 3
        assert got[26:] == payload and len(got) != 21           # so the players of before step 2b skip it
        assert sei.parse_sei(nal[4:]) == sei.Side(9, 7, 0x102, 3, payload)
    assert len(co.message(9, 7, 0xFFFFFFFF, 0)) == len(sei.sei_nal(9, 7, 0xFFFFFFFF)) + 5


def feed(live, rng, d, frames, mean_bytes=20000):
    """Frames whose filtered picture misses exactly a^T d (and noise); what the sender proposes."""
    out = []
    for f in range(frames):
        out.append((f, live.propose(mean_bytes)))
        if out[-1][1] is not None:
            live.sent(*out[-1][1][1:])
        a = np.concatenate([np.abs(rng.normal(0, 20, (16, 4000))), np.ones((1, 4000))])
        r = d.T @ a + rng.normal(0, 2, (24, 4000))
        live.stats.add(a @ a.T, a @ r.T, (r * r).sum(1), 4000)
    return [(f, p) for f, p in out if p is not None]


def test_live_corrections_use_only_the_past_and_keep_a_second_between_them():
    rng = np.random.default_rng(7)
    units = co.units_from_rms(np.full(16, 20.0))
    truth = np.zeros((17, 24), dtype=np.int64)
    truth[2, 0], truth[9, 5], truth[16, 16] = 20, -15, 9
    live = co.LiveCorrection(units, fps=30)
    first = feed(live, rng, co.matrix(truth, 4, units), 25)
    assert [f for f, _ in first] == [4] and live.ident == 1    # frames 0..3 are summed, then one suffices
    live2 = co.LiveCorrection(units, fps=30)
    truth2 = -truth
    feed(live2, rng, co.matrix(truth, 4, units), 10)
    second = feed(live2, rng, co.matrix(truth2, 4, units), 60)
    assert second and second[0][0] >= 25                       # the one-second wait after frame 4
    live2.scene_cut()
    assert live2.stats.frames == 0 and live2.wait == 0


def test_live_corrections_stay_silent_when_nothing_is_to_gain():
    rng = np.random.default_rng(8)
    live = co.LiveCorrection(co.units_from_rms(np.full(16, 20.0)), fps=30)
    assert feed(live, rng, np.zeros((17, 24)), 40, mean_bytes=100) == []


def test_a_scene_cut_is_not_fast_motion():
    live = co.LiveCorrection(co.units_from_rms(np.full(16, 20.0)), fps=30)
    live.stats.frames, live.wait = 9, 20
    assert not any(live.picture_moved(x) for x in (12.0, 20, 24, 36, 30, 39, 35))
    assert live.wait == 20
    assert live.picture_moved(120.0) and live.wait == 0 and live.stats.frames == 0
    calm = co.LiveCorrection(co.units_from_rms(np.full(16, 20.0)), fps=30)
    assert not any(calm.picture_moved(x) for x in (0.0, 0.1, 2, 8, 24))
    assert calm.picture_moved(58.0) and not calm.picture_moved(8.0)


def test_sender_rules_and_a_player_agree():
    """`SenderRules` over frames whose errors follow a hidden correction: the messages, read by a
    player's tracker, give the sender's state on every frame, also from every keyframe on."""
    from nvc.hybrid import sei
    rng = np.random.default_rng(4)
    units = np.full(17, 1024)
    units[:16] = 200
    hidden = rng.normal(0, 0.02, (17, 24))
    rules = co.SenderRules(9, units, 30.0)
    aus, states, held = [], [], []
    for f in range(150):
        key = f % 30 == 0
        if f:
            rules.moved(80.0 if f == 100 else 2.0)            # a scene cut
        levels = rules.levels([3, 4, 5])
        new = rules.propose()
        plain = {lv: 300.0 - 0.1 * abs(lv - 4) for lv in levels} | {15: 299.0}
        better = {lv: plain[lv] + (0.8 if f % 7 else -0.8) for lv in levels}
        more = {lv: plain[lv] + 1.5 for lv in levels}
        state, msg = rules.decide(key, lambda f=f: f, 60000 if key else 9000, plain, better if rules.held else {}, more if new else {})
        assert not key or msg
        aus.append(None if msg is None else sei.parse_sei(msg[4:]))
        states.append(state)
        held.append(rules.held[0] if state != 15 and state & co.CORRECTED else b"")
        a = np.vstack([np.abs(rng.normal(0, 5, (16, 600))).round(), np.ones((1, 600))])
        r = hidden.T @ a + rng.normal(0, 1, (24, 600))
        rules.add(a @ a.T, a @ r.T, (r ** 2).sum(1), 600)
    assert len(rules.sent_bytes) >= 4 and sum(map(bool, held)) > 60
    assert any(a and a.ident > sei.LATER for a in aus) or all(states[f] & co.CORRECTED for f in range(30, 150, 30))
    for start in range(0, 150, 30):
        t = sei.Tracker()
        for f in range(start, 150):
            now = t.next(aus[f], f % 30 == 0)
            assert not now.unknown and now.data == held[f] and now.level + (16 if now.ident else 0) == states[f], (start, f)
            assert aus[f] is None or aus[f].crc == f
    assert rules.held is None or rules.live.ident <= 127
