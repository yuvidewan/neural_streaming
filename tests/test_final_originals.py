"""The download of the final test's original camera and animation files (scripts/fetch_final_originals.py), on made-up files."""

from __future__ import annotations

import json
import lzma
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_final_originals as fo  # noqa: E402

W, H = 64, 32


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A small web server with byte ranges; the first reply for each file is cut off after `cut` bytes."""
    state = {"files": {}, "cut": 0, "seen": set()}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = state["files"][self.path.rsplit("/", 1)[1]]
            a, b = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers["Range"]).groups()
            a, b = int(a), int(b or len(data) - 1)
            body = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["cut"] and self.path not in state["seen"]:
                state["seen"].add(self.path)
                body = body[:state["cut"]]
            try:
                self.wfile.write(body)
            except OSError:
                pass
            self.close_connection = True

        def log_message(self, *_):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{s.server_port}/"
    for k, v in {"W": W, "H": H, "RAW_420": W * H * 3 // 2, "RAW_422": W * H * 2, "FRAMES": 5, "SKIP": 3, "Y4M": base, "UVG": base + "{}.7z",
                 "UVG_FRAMES": {"Jockey": 7}}.items():
        monkeypatch.setattr(fo, k, v)
    monkeypatch.setattr(fo.fc, "CLIPS", tmp_path / "clips")
    monkeypatch.setattr(fo.fc, "OUT", tmp_path / "out")
    monkeypatch.setattr(fo.time, "sleep", lambda _: None)
    yield state
    s.shutdown()


def pictures(n: int, size: int) -> list[bytes]:
    rng = np.random.default_rng(n)
    return [rng.integers(0, 256, size, dtype=np.uint8).tobytes() for _ in range(n)]


def y4m(head: str, frames: list[bytes]) -> bytes:
    return head.encode() + b"\n" + b"".join(b"FRAME\n" + f for f in frames)


def read(group: str, name: str) -> tuple[bytes, list[bytes]]:
    data = fo.path_of(group, name).read_bytes()
    head, rest = data[:data.index(b"\n") + 1], data[data.index(b"\n") + 1:]
    size = 6 + W * H * 3 // 2
    assert len(rest) % size == 0
    return head, [rest[i + 6:i + size] for i in range(0, len(rest), size)]


def test_first_frames_survive_a_dropped_connection(site):
    frames = pictures(9, W * H * 3 // 2)
    site["files"]["blue_sky_1080p25.y4m"] = y4m(f"YUV4MPEG2 W{W} H{H} F25:1 Ip A1:1", frames)
    site["cut"] = 5000
    info = fo.get_xiph("blue_sky")
    assert read("xiph", "blue_sky") == (f"YUV4MPEG2 W{W} H{H} F25:1 Ip A1:1 C420jpeg\n".encode(), frames[:5]) and not info["converted_from_422"]
    assert fo.check("xiph", "blue_sky", info)["problems"] == []


def test_422_is_converted_and_a_wrong_header_is_refused(site):
    frames = pictures(6, W * H * 2)
    site["files"]["aspen_1080p.y4m"] = y4m(f"YUV4MPEG2 W{W} H{H} F30000:1001 Ip A1:1 C422", frames)
    assert fo.get_xiph("aspen")["converted_from_422"]
    out = read("xiph", "aspen")[1]
    assert len(out) == 5 and all(a[:W * H] == b[:W * H] for a, b in zip(out, frames)) and out[0] == fo.fc.to_420(frames[0], W, H)
    site["files"]["blue_sky_1080p25.y4m"] = y4m(f"YUV4MPEG2 W{W} H{H} F25:1 Ip A1:1 C422", frames)      # not listed as 4:2:2
    site["files"]["riverbed_1080p25.y4m"] = y4m(f"YUV4MPEG2 W{W} H{H} F25:1 It A1:1", frames)            # interlaced
    for name in ("blue_sky", "riverbed"):
        with pytest.raises(ValueError, match="unexpected header"):
            fo.get_xiph(name)
        assert not fo.path_of("xiph", name).exists()


def test_a_packed_film_gives_the_frames_after_the_titles(site):
    frames = pictures(12, W * H * 3 // 2)
    data = y4m(f"YUV4MPEG2 C420jpeg W{W} H{H} F24:1 Ip A1:1", frames)
    site["files"]["big_buck_bunny_1080p24.y4m.xz"] = lzma.compress(data[:9000]) + lzma.compress(data[9000:])   # two streams in one file
    site["files"]["sintel_trailer_2k_1080p24.y4m"] = data
    site["cut"] = 7000
    for name in ("big_buck_bunny", "sintel_trailer"):
        fo.get_film(name)
        assert read("films", name)[1] == frames[3:8]


def test_a_uvg_archive_is_unpacked_and_cut(site, tmp_path):
    py7zr = pytest.importorskip("py7zr")
    frames = pictures(10, W * H * 3 // 2)
    (tmp_path / "a.yuv").write_bytes(b"".join(frames))
    with py7zr.SevenZipFile(tmp_path / "a.7z", "w") as z:
        z.write(tmp_path / "a.yuv", "Jockey_1920x1080.yuv")
    site["files"]["Jockey.7z"] = (tmp_path / "a.7z").read_bytes()
    site["cut"] = 4000
    info = fo.get_uvg("Jockey")
    assert read("uvg", "Jockey")[1] == frames[:7] and info["archive_bytes"] == len(site["files"]["Jockey.7z"])
    assert not list((tmp_path / "clips" / "_work").iterdir())
    (tmp_path / "short.yuv").write_bytes(b"".join(frames[:2]))
    with pytest.raises(ValueError, match="ends in frame 2"), (tmp_path / "short.yuv").open("rb") as f:
        list(fo.raw_frames(f, 3))


def test_the_list_is_the_one_in_the_plan():
    text = (ROOT / "docs" / "PLAN_hybrid.md").read_text(encoding="utf-8")
    text = text[text.index("## Amendment 1c, part 2"):]
    assert len(fo.XIPH) == 17 and len(fo.FILMS) == 4 and len(fo.UVG_FRAMES) == 7 and all(n in text for n in fo.XIPH)
    assert {n for n, x in fo.XIPH.items() if x[2]} == {"aspen", "controlled_burn", "red_kayak", "snow_mnt", "speed_bag", "touchdown_pass", "west_wind_easy"}
    assert not set(fo.XIPH) & {"crowd_run", "ducks_take_off", "in_to_tree", "old_town_cross", "park_joy"}            # left out by licence
    assert json.dumps(sorted(n for n, k in fo.UVG_FRAMES.items() if k == 300)) == '["Bosphorus", "Jockey"]'
