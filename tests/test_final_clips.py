"""The download and the checks of the final test's screen and game clips (scripts/fetch_final_clips.py)."""

from __future__ import annotations

import hashlib
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_final_clips as fc  # noqa: E402

HEAD = b"YUV4MPEG2 W16 H8 F60:1 Ip A0:0 C420jpeg\n"


def y4m(frames: int) -> bytes:
    return HEAD + b"".join(b"FRAME\n" + bytes([i % 256]) * (fc.frame_bytes(16, 8) - 6) for i in range(frames))


@pytest.fixture
def server():
    """Serves `data` with byte ranges and can cut a reply short, as a dropped connection does."""
    state = {"data": b"", "cut": 0, "asked": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            state["asked"].append(a)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(state['data'])}")
            body = state["data"][a:b + 1]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["cut"]:
                body, state["cut"] = body[:state["cut"]], 0
            self.wfile.write(body)
            self.close_connection = True

        def log_message(self, *_):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{s.server_port}/clip.y4m"
    yield state
    s.shutdown()


def job(state: dict, **changes) -> dict:
    data = state["data"]
    return {"name": "clip", "group": "games", "url": state["url"], "start": 0, "length": len(data), "whole": len(data), "head": b"", "w": 16, "h": 8, "fps": 60,
            "md5": hashlib.md5(data).hexdigest()} | changes


def test_the_list_is_the_one_in_the_plan():
    jobs = fc.jobs()
    assert len(jobs) == 17 and sum(j["group"] == "screen" for j in jobs) == 7 and len({j["name"] for j in jobs}) == 17
    assert sum(j["length"] for j in jobs) == 6_936_312_180 - 2 * 19        # two official excerpts have a header 19 bytes shorter
    for j in jobs:
        frames = j["length"] - (0 if j["head"] else j["length"] - fc.FRAMES * fc.frame_bytes(j["w"], j["h"]))
        assert frames == fc.FRAMES * fc.frame_bytes(j["w"], j["h"]) and j["start"] + j["length"] <= j["whole"]
    csgo = next(j for j in jobs if j["name"] == "CSGO")
    assert (csgo["start"], csgo["start"] + csgo["length"] - 1) == (5_539_633_131, 5_943_985_910)
    text = (ROOT / "docs" / "PLAN_hybrid.md").read_text(encoding="utf-8")
    text = text[text.index("## Amendment 1c, part 1"):]
    assert all(j["name"] in text for j in jobs)


def test_a_dropped_download_goes_on_where_it_stopped(server, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "CLIPS", tmp_path)
    server["data"], server["cut"] = y4m(fc.FRAMES), 5000
    j = job(server)
    try:
        fc.fetch(j)
    except OSError:
        assert not fc.path_of(j).exists()                    # a part is never taken for the clip
        fc.fetch(j)
    assert server["asked"] == [0, 5000] and fc.path_of(j).read_bytes() == server["data"]
    assert fc.check(j, fc.path_of(j))["problems"] == []
    assert "already" in fc.fetch(j) and len(server["asked"]) == 2


def test_an_excerpt_is_the_right_frames_with_a_header(server, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "CLIPS", tmp_path)
    server["data"], one = y4m(200), fc.frame_bytes(16, 8)
    j = job(server, start=len(HEAD) + 40 * one, length=fc.FRAMES * one, head=HEAD, md5=None)
    fc.fetch(j)
    data = fc.path_of(j).read_bytes()
    assert data == HEAD + server["data"][len(HEAD) + 40 * one:len(HEAD) + 170 * one] and data[len(HEAD) + 6] == 40
    assert fc.check(j, fc.path_of(j))["problems"] == []


def test_a_changed_or_broken_file_is_noticed(server, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "CLIPS", tmp_path)
    server["data"] = y4m(fc.FRAMES)
    with pytest.raises(OSError, match="may have changed"):
        fc.fetch(job(server, whole=len(server["data"]) + 1))
    j, path = job(server), tmp_path / "x.y4m"
    good = server["data"]
    for bad, why in [(good[:-1], "broken"), (good[:len(HEAD)] + b"frame\n" + good[len(HEAD) + 6:], "broken"), (y4m(129), "129 frames"),
                     (good[:-1] + b"\xff", "MD5"), (good.replace(b"F60:1", b"F30:1"), "F60:1"), (good.replace(b"C420jpeg", b"C444jpeg"), "4:2:0")]:
        path.write_bytes(bad)
        assert any(why in p for p in fc.check(j, path)["problems"]), why


def test_correlation_tells_the_same_picture_from_another():
    import numpy as np

    a = np.random.default_rng(1).normal(size=14400)
    assert fc.correlation(a, 0.5 * a + 3) > 0.999 and abs(fc.correlation(a, np.roll(a, 7))) < 0.1 and fc.correlation(a, a * 0) == 0.0


def test_422_to_420_keeps_luma_and_puts_colour_between_the_two_rows():
    w, h, n = 64, 96, 3
    y = np.random.default_rng(1).integers(0, 256, (n, h, w), dtype=np.uint8)
    down = np.broadcast_to((20 + 2 * np.arange(h))[:, None], (h, w // 2)).astype(np.uint8)       # changes from row to row
    across = np.broadcast_to(40 + 5 * np.arange(w // 2), (h, w // 2)).astype(np.uint8)            # changes from column to column
    out = np.frombuffer(fc.to_420(b"".join(f.tobytes() + down.tobytes() + across.tobytes() for f in y), w, h), np.uint8).reshape(n, -1)
    for f in range(n):
        assert (out[f, :w * h].reshape(h, w) == y[f]).all()
        u, v = out[f, w * h:].reshape(2, h // 2, w // 2)
        assert (u[6:-6] == (21 + 4 * np.arange(h // 2))[6:-6, None]).all()                      # the middle of rows 2k and 2k+1
        assert (v == across[::2]).all()                                                          # nothing moves sideways
    with pytest.raises(ValueError):
        fc.to_420(bytes(100), w, h)
