"""docs/PLAN_hybrid_pilot.md: the post-filter's budget (at most 10,000 MAC per luma pixel at
1920x1080, PyTorch's FLOP counter, MAC = FLOP / 2), its untrained identity, the sender's
per-frame choice (never worse than "off"), the CRF labels, the training pairs and the verdict
rule. A filter over budget is not a valid pilot, so this test guards every run."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from nvc.hybrid.filter import (CONFIG_PATH, LEVELS, OFF, PostFilter, choose_frame, count_macs,
                               crf_level, load_config, macs_per_pixel, to_uint8)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

BUDGET = 10_000


def test_configured_filter_within_budget():
    macs = macs_per_pixel(PostFilter(load_config(CONFIG_PATH)).eval())
    assert 5_000 < macs <= BUDGET, macs        # the lower bound catches a broken counter


def test_the_counter_counts_a_known_layer():
    conv = torch.nn.Conv2d(8, 16, 3, padding=1)
    assert count_macs(lambda: conv(torch.zeros(1, 8, 10, 10))) == 8 * 16 * 9 * 100


def test_untrained_filter_is_identity_at_any_even_size():
    model = PostFilter().eval()
    for h, w in ((64, 64), (480, 854), (38, 70)):
        y = torch.randint(0, 256, (2, 1, h, w), dtype=torch.uint8)
        u = torch.randint(0, 256, (2, 1, h // 2, w // 2), dtype=torch.uint8)
        v = torch.randint(0, 256, (2, 1, h // 2, w // 2), dtype=torch.uint8)
        with torch.no_grad():
            out = model(y.float() / 255, u.float() / 255, v.float() / 255, torch.tensor([0, 14]))
        assert all(torch.equal(to_uint8(o), p) for o, p in zip(out, (y, u, v)))


def test_forward_backward_reaches_every_part():
    model = PostFilter().train()
    y, u, v = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 16, 16), torch.rand(2, 1, 16, 16)
    out = model(y, u, v, torch.tensor([3, 11]))
    loss = sum((o - t.flip(-1)).pow(2).mean() for o, t in zip(out, (y, u, v)))
    loss.backward()
    assert model.tail.weight.grad.abs().sum() > 0
    torch.optim.SGD(model.parameters(), lr=1.0).step()   # the tail is no longer zero
    model.zero_grad()
    out = model(y, u, v, torch.tensor([3, 11]))
    sum(o.sum() for o in out).backward()
    assert model.film.weight.grad[[3, 11]].abs().sum() > 0
    assert model.film.weight.grad[[0, 5]].abs().sum() == 0     # only the used levels learn


def _frame(h=32, w=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randint(0, 256, (1, 1, hh, ww), dtype=torch.uint8, generator=g)
                 for hh, ww in ((h, w), (h // 2, w // 2), (h // 2, w // 2)))


def test_identity_filter_chooses_off():
    src, dec = _frame(seed=0), _frame(seed=1)
    choice, planes, scores = choose_frame(PostFilter().eval(), src, dec)
    assert choice == OFF and len(scores) == LEVELS + 1
    assert all(torch.equal(p, d) for p, d in zip(planes, dec))


def test_choice_is_never_worse_than_off():
    torch.manual_seed(0)
    model = PostFilter().eval()
    torch.nn.init.normal_(model.tail.weight, std=0.05)
    torch.nn.init.normal_(model.film.weight, std=0.5)
    src, dec = _frame(seed=2), _frame(seed=3)
    choice, planes, scores = choose_frame(model, src, dec)
    best = max(scores)
    assert scores[choice if choice != OFF else LEVELS] == best
    assert best >= scores[LEVELS]


def test_crf_levels():
    assert [crf_level(c) for c in (10, 18, 19, 20, 32, 45, 46, 51)] == [0, 0, 0, 1, 7, 13, 14, 14]


@needs_ffmpeg
def test_pairs_round_trip(tmp_path):
    from nvc.hybrid import pairs as hp
    w, h, n = 64, 48, 4
    rng = np.random.default_rng(0)
    base = np.linspace(0, 255, w * h * 3 // 2).astype(np.uint8)
    source = np.concatenate([np.roll(base, 3 * k) for k in range(n)])
    source = np.clip(source.astype(int) + rng.integers(-3, 4, source.size), 0, 255).astype(np.uint8)
    decoded, size = hp.encode_decode(source, w, h, 30)
    assert decoded.shape == source.shape and size > 0
    writer = hp.PairWriter(tmp_path, "toy")
    writer.add(source, [decoded, source], w, h, [30, 18], {"clip": "toy"})
    assert not hp.is_complete(tmp_path, "toy")
    writer.close()
    assert hp.is_complete(tmp_path, "toy")
    data = hp.PairDataset(tmp_path, ["toy"], crop=32, align=16)
    assert len(data) == 2 * n
    luma, chroma, level = data[n + 1]           # second version (crf 18), frame 1
    assert luma.shape == (2, 32, 32) and chroma.shape == (4, 16, 16) and level == 0
    luma, chroma, level = data[1]               # first version (crf 30), frame 1
    assert level == crf_level(30)


def test_verdict_rule():
    import hybrid_pilot as hyb

    def s(mean, robust):
        return {"mean": mean, "robust_wins": robust}
    assert hyb.verdict_from(s(-6.0, 3), True) == "GO"
    assert hyb.verdict_from(s(-6.0, 2), True) == "GRAY"
    assert hyb.verdict_from(s(-3.0, 4), True) == "GRAY"
    assert hyb.verdict_from(s(-1.9, 0), True) == "STOP"
    assert hyb.verdict_from(s(-2.0, 0), True) == "GRAY"
    assert hyb.verdict_from(s(-9.0, 4), False) == "INVALID"


def test_eval_crfs_are_the_plans():
    import hybrid_pilot as hyb
    assert hyb.EVAL_CRFS == tuple(range(20, 45, 2)) and len(hyb.EVAL_CRFS) == 13
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config["train"]["hours"] <= 24


def test_holdout_split_is_fixed_and_about_five_percent():
    from nvc.hybrid import pairs as hp
    records = [{"clip": f"{g:05d}/{c:04d}", "offset": 0} for g in range(50) for c in range(40)]
    held = [hp.is_holdout("vimeo4", r) for r in records]
    assert held == [hp.is_holdout("vimeo4", r) for r in records]       # no randomness
    assert 0.035 < sum(held) / len(held) < 0.065


@needs_ffmpeg
def test_holdout_datasets_are_disjoint(tmp_path):
    from nvc.hybrid import pairs as hp
    w, h, n = 32, 32, 2
    source = np.full(n * w * h * 3 // 2, 128, np.uint8)
    writer = hp.PairWriter(tmp_path, "toy")
    clips = [f"c{i}" for i in range(60)]
    for clip in clips:
        writer.add(source, [source], w, h, [30], {"clip": clip})
    writer.close()
    train = hp.PairDataset(tmp_path, ["toy"], crop=32, holdout="exclude")
    held = hp.PairDataset(tmp_path, ["toy"], crop=32, holdout="only")
    names = lambda d: {r["clip"] for _, _, r in d.items}
    assert names(train).isdisjoint(names(held)) and names(train) | names(held) == set(clips)
    assert len(held) > 0
