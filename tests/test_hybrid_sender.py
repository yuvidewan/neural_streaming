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
