"""Our rebuild of the published small post-processor (src/nvc/hybrid/rebuilt.py) and its training script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_rebuilt as hr  # noqa: E402
from nvc.hybrid import pairs as hp  # noqa: E402
from nvc.hybrid.filter import count_macs  # noqa: E402
from nvc.hybrid.rebuilt import RebuiltPostProcessor  # noqa: E402


def test_size_matches_the_paper():
    net = RebuiltPostProcessor().eval()
    y, c = torch.rand(1, 1, 1088, 1920), torch.rand(1, 1, 544, 960)
    paper = []                                             # the paper's tool counts every layer at its output size
    for m in net.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            m.register_forward_hook(lambda m, _, o: paper.append(o.numel() * m.kernel_size[0] ** 2 * (m.in_channels // m.groups)))
    with torch.no_grad():
        exact = count_macs(lambda: net(y, c, c)) / y.numel()
    assert sum(p.numel() for p in net.parameters()) == 8188
    assert sum(paper) / y.numel() == 506 and round(exact) == 403


def test_starts_close_to_no_change_and_takes_any_even_size():
    torch.manual_seed(1)
    net = RebuiltPostProcessor().eval()
    for h, w in ((1080, 1920), (270, 480), (90, 78)):
        y, u, v = torch.rand(1, 1, h, w), torch.rand(1, 1, h // 2, w // 2), torch.rand(1, 1, h // 2, w // 2)
        with torch.no_grad():
            out = net(y, u, v)
        assert [tuple(o.shape) for o in out] == [tuple(p.shape) for p in (y, u, v)]
        assert all(float((a - b).abs().max()) < 0.05 for a, b in zip(out, (y, u, v)))


def test_the_second_block_starts_only_when_the_last_hour_still_helped():
    checks = [{"hours": h / 4, "gain_db": 0.2 + 0.001 * h} for h in range(17)]             # +0.004 dB in the last hour
    assert not hr.still_rising(checks, 4.0)
    assert hr.still_rising([*checks[:-1], {"hours": 4.01, "gain_db": 0.2181}], 4.0)
    assert [hr.learning_rate(h, 4.0) for h in (0, 2.99, 3.0, 3.99, 4.0, 7.1)] == [hr.LR, hr.LR, 0.1 * hr.LR, 0.1 * hr.LR, hr.LR, 0.1 * hr.LR]


def _pairs(root: Path, half: bool) -> None:
    w, h, n = 320, 288, 3
    writer = hp.PairWriter(root, "toy", {"arm": "toy"})
    for clip in range(40):
        ramp = 20 + np.add.outer(np.arange(h), np.arange(w)) % 200                       # everything decoded is 5 too dark
        src = np.concatenate([np.concatenate([(ramp + 10 * f).ravel(), np.full(w * h // 2, 90 + f)]) for f in range(n)]).astype(np.uint8)
        if half:
            low = np.concatenate([np.concatenate([p.reshape(rows, cols)[::2, ::2].ravel() for p, rows, cols in (
                (fr[:w * h], h, w), (fr[w * h:w * h * 5 // 4], h // 2, w // 2), (fr[w * h * 5 // 4:], h // 2, w // 2))]) for fr in src.reshape(n, -1)])
            writer.add(src, [low - 5], w, h, [30], {"clip": str(clip)}, versions=[{"qps": [30.0] * n, "idr": [True, False, False]}], low=(w // 2, h // 2))
        else:
            writer.add(src, [src - 5], w, h, [30], {"clip": str(clip)})
    writer.close()


def test_a_short_training_run_learns_stops_and_goes_on(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hr, "BATCH", 4)
    monkeypatch.setattr(hr, "CHECK_MINUTES", 0.02)
    for size in ("full", "half"):
        root, out = tmp_path / size, tmp_path / f"out_{size}"
        root.mkdir()
        _pairs(root, size == "half")
        monkeypatch.setitem(hr.v2.UP_GROUPS, "camera", (["toy"], 1.0))
        argv = ["x", "--size", size, "--out", str(out), "--pairs", str(root), "--sets", "toy", "--workers", "0", "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", [*argv, "--block-hours", "0.0015"])
        monkeypatch.setattr(hr, "MAX_BLOCKS", 1)
        assert hr.main() == 0
        state = json.loads((out / "state.json").read_text())
        assert state["done"] and state["best"] > 0 and state["best"] == max(c["gain_db"] for c in state["checks"])
        assert hr.main() == 0 and "finished already" in capsys.readouterr().out
        saved = torch.load(out / "resume.pt", weights_only=False)                 # a stop in the middle
        saved["state"]["done"] = False
        torch.save(saved, out / "resume.pt")
        monkeypatch.setattr(sys, "argv", [*argv, "--block-hours", "0.0022"])
        assert hr.main() == 0
        text = capsys.readouterr().out
        assert f"resumed at step {state['step']}" in text and json.loads((out / "state.json").read_text())["step"] > state["step"]
