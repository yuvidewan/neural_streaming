"""Step 3 of docs/PLAN_more_savings.md: going on from an integer filter, with averaged weights, a cosine
cut of the learning rate, a loss that counts dB, and a resume."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid  # noqa: E402
from nvc.hybrid import intfilter as qi  # noqa: E402
from nvc.hybrid.filter import PostFilter  # noqa: E402

SHIPPED = Path("C:/hybrid_scratch/h2_fix")


def same(a: dict, b: dict) -> bool:
    return all(np.array_equal(a["layers"][n][k], b["layers"][n][k]) for n in a["layers"] for k in a["layers"][n])


@pytest.mark.skipif(not (SHIPPED / "int_best.pt").is_file(), reason="the shipped filter is not on this machine")
def test_the_start_is_the_shipped_filter_itself():
    qat = hybrid.started_qat(SHIPPED / "int_best.pt", torch.device("cpu"))
    assert same(qi.export_int(qat), hybrid.load_tables(SHIPPED / "int_tables.npz"))


def test_the_db_loss_counts_every_crop_by_its_db():
    """Halving a crop's error counts the same whether the error was large or small; near a perfect
    picture (the rounding of the output) it no longer counts."""
    src = [torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)]

    def loss(mse):
        return float(hybrid.int_loss([torch.full_like(p, mse ** 0.5) for p in src], src, "db"))
    big, small = loss(4e-3) - loss(2e-3), loss(4e-4) - loss(2e-4)
    assert big == pytest.approx(small, rel=0.01) and big > 0
    assert loss(4e-8) - loss(2e-8) < 0.05 * small
    assert float(hybrid.int_loss([p + 0.1 for p in src], src)) == pytest.approx(0.01)


class Crops(torch.utils.data.Dataset):
    def __init__(self, *_args, **_kw):
        g = torch.Generator().manual_seed(1)
        src = torch.randint(30, 226, (64, 1, 8, 8), generator=g).float()
        self.y = torch.nn.functional.interpolate(src, 32, mode="bilinear")
        self.dec = (self.y + 12 * torch.randn(self.y.shape, generator=g)).clamp(0, 255)

    def __len__(self):
        return 64

    def __getitem__(self, i):
        luma = torch.cat([self.y[i], self.dec[i]]).round().to(torch.uint8)
        c = luma[:, ::2, ::2]
        return luma, torch.stack([c[0], c[0], c[1], c[1]]), i % 15


@pytest.fixture
def world(monkeypatch, tmp_path):
    data = Crops()
    items = [data[i] for i in range(16)]
    val = (torch.stack([i[0] for i in items]), torch.stack([i[1] for i in items]), torch.tensor([i[2] for i in items]))
    monkeypatch.setattr(hybrid.pilot, "validation_crops", lambda *a: val)
    monkeypatch.setattr(hybrid.hp, "PairDataset", Crops)
    monkeypatch.setattr(hybrid, "INT_VALIDATE_MINUTES", 0.03)
    torch.manual_seed(0)
    base = PostFilter({"unshuffle": 4, "channels": 8, "body": 2, "tail_init_std": 0.01})
    qat = qi.QATFilter(base).eval()
    src, dec = hybrid.pilot.split_batch(val[0], val[1])
    qi.calibrate(qat, [(*dec, val[2])], last_positive=True)
    start = tmp_path / "int_best.pt"
    torch.save({"model": qat.base.state_dict(), "config": qat.config, "s_h": qat.s_h.tolist(), "s_r": qat.s_r.tolist()}, start)

    def train(name, *more):
        out = tmp_path / name
        assert hybrid.main(["train-int", "--start", str(start), "--pairs", str(tmp_path), "--out", str(out), "--device", "cpu",
                            "--workers", "0", "--no-pin", *more]) == 0
        return out, json.loads((out / "state.json").read_text(encoding="utf-8"))
    return train


@pytest.mark.parametrize("loss", ["mse", "db"])
@pytest.mark.parametrize("scales", [[], ["--learn-scales"]])
def test_going_on_with_averaged_weights(world, monkeypatch, loss, scales):
    monkeypatch.setattr(hybrid, "AVERAGE", 0.98)
    out, state = world("run", "--average", "--cosine", "--loss", loss, "--hours", "0.0013", *scales)
    gains = [v["int_gain_db"] for v in state["validation"]]
    assert len(gains) >= 3 and state["best"] == max(gains) and max(gains) > gains[0] + 0.05
    # the best check's files hold one and the same filter, and it is the averaged one
    kept = hybrid.started_qat(out / "int_best.pt", torch.device("cpu"))
    assert same(qi.export_int(kept), hybrid.load_tables(out / "int_tables.npz"))


def test_the_average_is_what_is_checked(world, monkeypatch):
    """With an average that never moves, every check gives the start's gain; without it, training shows."""
    monkeypatch.setattr(hybrid, "AVERAGE", 1.0)
    _, state = world("still", "--average", "--hours", "0.001")
    assert len({v["int_gain_db"] for v in state["validation"]}) == 1 and state["step"] > 3
    _, moved = world("moved", "--hours", "0.001")
    assert len({v["int_gain_db"] for v in moved["validation"]}) > 1


def test_resume(world, capsys):
    out, first = world("again", "--average", "--cosine", "--resume", "--hours", "0.0008")
    _, second = world("again", "--average", "--cosine", "--resume", "--hours", "0.0016")
    assert "resumed at step" in capsys.readouterr().out
    n = len(first["validation"])
    assert second["validation"][:n] == first["validation"] and second["step"] > first["step"]
    assert second["best"] >= first["best"]


def test_a_start_is_needed(tmp_path):
    with pytest.raises(SystemExit):
        hybrid.main(["train-int", "--pairs", str(tmp_path), "--out", str(tmp_path), "--device", "cpu"])


def state(best, first=0.37, done=True):
    return {"best": best, "seconds": 7200.0 if done else 3000.0, "hours": 2.0, "step": 9, "validation": [{"int_gain_db": first}, {"int_gain_db": best}]}


def test_the_bars_of_step_3():
    import hybrid_step3 as s3
    shipped = {"best": 0.4183}
    good, poor = s3.choose_start(state(0.43), shipped), s3.choose_start(state(0.41), shipped)
    assert good["filter"] == "s3_a" and good["learned_scales"] and poor["filter"] == "pilot_fix" and not poor["learned_scales"]
    assert s3.choose_start(state(0.42), shipped)["filter"] == "s3_a"            # better, though it missed its own bar
    with pytest.raises(SystemExit):
        s3.choose_start(state(0.43, done=False), shipped)
    assert s3.judge("a", state(0.428), None, 0)["passed"] and not s3.judge("a", state(0.4279), None, 0)["passed"]
    assert not s3.judge("a", state(0.44), None, 1)["passed"]                    # not exact
    assert s3.judge("b", state(0.4401, 0.43), good, 0)["passed"] and not s3.judge("b", state(0.4399, 0.43), good, 0)["passed"]
    with pytest.raises(SystemExit):
        s3.judge("b", state(0.45, 0.41), good, 0)                               # did not begin where it should have
    a, b, c = (s3.judge("a", state(x), None, d) for x, d in ((0.43, 0), (0.44, 0), (0.45, 2)))
    assert s3.best_passed([a, b, c]) is b and s3.best_passed([c, None]) is None


def test_when_a_candidate_replaces_the_shipped_filter():
    import hybrid_step3 as s3

    def rates(first, others):
        return {s3.FIRST: {"pilot_fix": {"x": -8.0, "y": -9.0}, "candidate": {"x": -8.0 - first, "y": -9.0 - first}},
                **{b: {"pilot_fix": {"x": -7.0}, "candidate": {"x": -7.0 - others}} for b in s3.OTHERS}}
    assert s3.decide(rates(0.31, 0.0))["replaces"] and not s3.decide(rates(0.29, 1.0))["can_replace"]
    assert not s3.decide(rates(1.0, -0.01))["replaces"]
    only = s3.decide({s3.FIRST: rates(0.5, 0)[s3.FIRST]})
    assert only["can_replace"] and not only["replaces"]                         # the other bases are still to be measured


def test_when_the_light_filter_is_replaced(monkeypatch, tmp_path):
    import hybrid_step3 as s3

    def rates(first, others):
        return {b: {"light": {"x": -3.0, "y": -2.0}, "candidate": {"x": -3.0 - g, "y": -2.0 - g}}
                for b, g in ((s3.FIRST, first), *((b, others) for b in s3.OTHERS))}

    def replaced(*x):
        return s3.decide(rates(*x), s3.LIGHT_POINTS, "light")["replaces"]
    assert replaced(0.51, 0.0) and not replaced(0.49, 1.0) and not replaced(1.0, -0.01)

    # the mean is over all eight results, and a missing set is no result
    monkeypatch.setattr(s3, "rates_of", lambda _f, _b, s: {"A": -4.0, "B": -2.0} if s == "camera720" else {"A": -1.0, "B": -3.0})
    assert s3.light_rates("light", s3.FIRST) == {"720p/A": -4.0, "720p/B": -2.0, "480p/A": -1.0, "480p/B": -3.0}
    monkeypatch.setattr(s3, "rates_of", lambda _f, _b, s: {"A": -4.0} if s == "camera720" else None)
    assert s3.light_rates("light", s3.FIRST) is None


def test_which_loss_the_light_filter_gets(monkeypatch, tmp_path):
    """Trial C's loss if C passed its bar and is not worse than pilot_fix on the camera videos."""
    import hybrid_step3 as s3
    monkeypatch.setattr(s3, "OUT", tmp_path)

    def loss(passed, points=None):
        for t, ok in zip("abc", passed):
            (tmp_path / f"gate_{t}.json").write_text(json.dumps({"trial": t, "best_db": 0.4, "passed": ok}), encoding="utf-8")
        if points is not None:
            (tmp_path / "verdict.json").write_text(json.dumps({"points_better": {s3.FIRST: points}}), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["hybrid_step3.py", "light-start"])
        assert s3.main() == 0
        return json.loads((tmp_path / "light_start.json").read_text(encoding="utf-8"))["loss"]
    no, c = (False, False, False), (False, False, True)
    with pytest.raises(SystemExit):
        loss((False, False))                                                    # trial C not judged yet
    assert loss(no) == "mse"
    with pytest.raises(SystemExit):
        loss(c)                                                                 # passed, not yet on the camera videos
    assert loss(c, 0.1) == loss(c, 0.0) == "db" and loss(c, -0.01) == "mse"
    with pytest.raises(SystemExit):
        loss((True, False, False))                                              # its setting is not built in


class MixedCrops(Crops):
    """Crops of all three groups; the screen ones are lossless already, as some real ones are."""
    names, items, cumulative = ["davis_v2", "screen_v2", "anim_v2"], [(0, 0, {}), (1, 0, {}), (2, 0, {})], np.array([32, 48, 64])

    def __init__(self):
        super().__init__()
        self.dec[32:48] = self.y[32:48]


@pytest.mark.parametrize("loss", ["mse", "db"])
def test_the_long_runs_trainer_with_both_losses(monkeypatch, tmp_path, capsys, loss):
    import hybrid_v2_train as t
    monkeypatch.setattr(t, "dataset", lambda _root, _holdout: MixedCrops())
    monkeypatch.setattr(t, "qi_macs", lambda _base: 0.0)
    monkeypatch.setitem(t.MODELS, "light_fix", {"channels": 8, "hours": 8.0, "kind": "filter"})
    for name, value in (("BATCH", 8), ("VALIDATION_CROPS", 32), ("VALIDATE_MINUTES", 0.05), ("LR", 2e-3),
                        ("GROUPS", t.GROUPS), ("KIND", t.KIND), ("SMOKE", False)):
        monkeypatch.setattr(t, name, value)
    monkeypatch.setenv("HYBRID_WORKERS", "0")

    def train(hours, which=loss):
        monkeypatch.setattr(sys, "argv", ["hybrid_v2_train.py", "--model", "light_fix", "--device", "cpu", "--pairs", str(tmp_path),
                                          "--out", str(tmp_path), "--hours", str(hours), "--loss", which])
        assert t.main() == 0
        return json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    first = train(0.004)
    checks = first["validation"]
    assert first["loss"] == loss and first["done"] and len(checks) >= 4
    assert checks[-1]["groups"]["camera"] > 1 and checks[-1]["last_point_dead"] == 0        # the lossless crops did not kill it
    late = [v for v in checks if v["score"] == "crops"]
    if loss == "db":                                                            # its own loss only in the last quarter
        assert late == checks[-len(late):] and late[0]["step"] == first["loss_switched_at"] and len(late) >= 2
        assert first["best"] == max(v["groups"]["crops"] for v in late) >= late[0]["groups"]["crops"] + 0.02
        assert first["best_mse"] == max(v["groups"]["all"] for v in checks if v not in late) and (tmp_path / "mse_best.pt").is_file()
    else:
        assert not late and first["best"] == max(v["groups"]["all"] for v in checks)
    kept = torch.load(tmp_path / "int_best.pt", weights_only=False)
    assert kept["int_gain_db"] == first["best"] and hybrid.load_tables(tmp_path / "int_tables.npz")["layers"]
    with pytest.raises(SystemExit):
        train(0.005, "db" if loss == "mse" else "mse")                          # a run keeps its loss
    assert train(0.0045)["step"] > first["step"] and "resumed at step" in capsys.readouterr().out


def test_the_light_filter_is_trained_like_full_fix():
    import hybrid_v2_eval as e
    import hybrid_v2_train as t
    assert t.MODELS["light_fix"] == t.MODELS["light"] == {**t.MODELS["full_fix"], "channels": 32, "hours": 8.0}
    assert "positive part" in t.CALIBRATION_SCHEDULE and e.models_dir("light_fix") == Path("C:/hybrid_scratch/v2_light_fix")
    assert list(e.MODELS.values()).count(e.MODELS["light_fix"]) == 1 and e.MODELS["light_fix"] < 16
