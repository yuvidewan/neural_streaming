"""The sender's level rule (docs/PLAN_hybrid.md, gate H1, amendment 1a)."""

from __future__ import annotations

import torch

from nvc.hybrid import sender
from nvc.hybrid.filter import LEVELS, OFF, PostFilter


def test_pick_follows_the_pilot_tie_rule():
    assert sender.pick({OFF: 10.0, 0: 10.0, 1: 10.0}) == OFF
    assert sender.pick({OFF: 10.0, 0: 10.5, 1: 10.5, 2: 10.2}) == 0
    assert sender.pick({OFF: 10.0, 3: 9.0, 4: 11.0}) == 4


def test_candidates_are_clipped():
    assert sender.candidates(0) == [0, 1]
    assert sender.candidates(LEVELS - 1) == [LEVELS - 2, LEVELS - 1]
    assert sender.candidates(5) == [4, 5, 6]


def test_fit_map_rules():
    fit = sender.fit_map([(30, 3), (30, 5), (30, 4), (40, 2), (35, OFF), (35.4, OFF)])
    table = fit["map"]
    assert len(table) == sender.MAX_QP + 1
    assert fit["median_per_qp"] == {"30": 4, "40": 2}
    assert table[30] == 4
    assert table[0] == 4                           # nearest fitted QP
    assert table[35] == 4                          # tie between 30 and 40 goes to the lower QP
    assert table[40] == 4                          # made non-decreasing
    assert all(a <= b for a, b in zip(table, table[1:]))


def test_fit_map_needs_frames():
    try:
        sender.fit_map([(30, OFF)])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_identity_filter_scores_every_level_like_off():
    model = PostFilter({"unshuffle": 4, "channels": 8, "body": 2, "tail_init_std": 0.0}).eval()
    g = torch.Generator().manual_seed(0)
    src = tuple(torch.randint(0, 256, s, generator=g, dtype=torch.uint8)
                for s in ((1, 1, 32, 48), (1, 1, 16, 24), (1, 1, 16, 24)))
    dec = tuple(torch.randint(0, 256, p.shape, generator=g, dtype=torch.uint8) for p in src)
    cand, psnr = sender.score_levels(model, src, dec, levels=[2, 3, 4])
    assert psnr.shape == (4, 3)
    assert torch.equal(psnr[0], psnr[-1])
    scores = {lv: sender.weighted(psnr[i]) for i, lv in enumerate([2, 3, 4])}
    scores[OFF] = sender.weighted(psnr[-1])
    assert sender.pick(scores) == OFF


def test_sticky_level_waits_until_a_message_pays():
    s = sender.StickyLevel(message_bytes=30, db_is_worth=0.2, window=10)
    assert s.choose({OFF: 0.0, 4: 8.0}, True, 1000) == 4
    # staying loses 0.05 dB a frame = 10 bytes a frame of 1000: the 4th frame passes 30 bytes
    got = [s.choose({OFF: 0.0, 4: 8.0, 5: 8.4}, False, 1000) for _ in range(5)]
    assert got == [4, 4, 4, 5, 5] or got == [4, 4, 5, 5, 5]
    assert s.debt == 0.0


def test_sticky_level_does_not_flip_with_alternating_frames():
    s, changes, last = sender.StickyLevel(), 0, None
    for f in range(96):
        best = 4 if f % 2 else 8
        level = s.choose({OFF: 0.0, 4: 8.0 + 0.08 * (best == 4), 8: 8.0 + 0.08 * (best == 8)}, f == 0, 150)
        changes += level != last
        last = level
    assert changes == 1                                        # the old rule: 96


def test_sticky_level_is_free_with_a_message_and_scores_the_level_in_force():
    s = sender.StickyLevel()
    assert s.levels([3, 4, 5]) == [3, 4, 5]
    assert s.choose({OFF: 0.0, 3: 1.0}, True, 500) == 3
    assert s.levels([7, 8, 9]) == [3, 7, 8, 9] and s.levels([2, 3, 4]) == [2, 3, 4]
    assert s.choose({OFF: 0.0, 3: 1.0, 8: 1.001}, True, 500) == 8
    assert s.choose({OFF: 9.0, 8: 1.0}, False, 50000) == OFF    # a big loss switches at once
    assert s.levels([7, 8, 9]) == [7, 8, 9]                     # "off" is always scored


def test_sticky_level_only_uses_the_past():
    a, b = sender.StickyLevel(), sender.StickyLevel()
    rows = [({OFF: 0.0, 4: 8.0, 5: 8.0 + 0.1 * (k % 3)}, k == 0, 300 + 10 * k) for k in range(20)]
    first = [a.choose(*r) for r in rows[:10]]
    assert first == [b.choose(*r) for r in rows][:10]


def test_mean_bytes_spreads_the_key_frame():
    s = sender.StickyLevel()
    s.choose({OFF: 0.0}, True, 6000)
    for _ in range(3):
        s.choose({OFF: 0.0}, False, 100)
    assert s.mean_bytes() == 100 + 6000 / sender.KEY_PERIOD        # not 1575, the plain mean
    for _ in range(26):
        s.choose({OFF: 0.0}, False, 100)
    s.choose({OFF: 0.0}, True, 3000)                               # 30 frames after the first
    assert s.mean_bytes() == 100 + 3000 / 30
    s.choose({OFF: 0.0}, True, 100, key=False)                     # a free message is not a key frame
    assert s.period == 30 and s.mean_bytes() == 200
