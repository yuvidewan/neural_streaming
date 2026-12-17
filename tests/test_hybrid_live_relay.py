"""The live relay (web/hybrid/serve.py): a sender streams MPEG-TS in, viewers read it out from the
last keyframe, at any time."""

from __future__ import annotations

import http.client
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from nvc.hybrid import sei

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web" / "hybrid"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")


def aus_of_ts(data: bytes) -> list[bytes]:
    es = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "mpegts", "-i", "-", "-map", "0:v",
                         "-c", "copy", "-f", "h264", "-"], input=data, capture_output=True, check=True).stdout
    sp = sei.AccessUnitSplitter()
    return [b"".join(sei.START + n for n in sei.split_nals(a)) for a in sp.feed(es) + sp.flush()]


def test_viewers_join_at_any_time(tmp_path):
    from serve import make_server
    from test_hybrid_ts_js import make_ts
    ts_path, _ = make_ts(tmp_path)
    ts = ts_path.read_bytes()
    server = make_server(0, tmp_path, tmp_path)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    half = threading.Event()
    early: dict = {}

    def send() -> None:
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.putrequest("POST", "/live/t")
        c.putheader("Transfer-Encoding", "chunked")
        c.endheaders()
        for i in range(0, len(ts), 2000):
            b = ts[i:i + 2000]
            c.send(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            if i >= len(ts) // 2:
                half.set()
            time.sleep(0.01)
        c.send(b"0\r\n\r\n")
        assert c.getresponse().status == 200

    def view(store: dict, key: str) -> None:
        for _ in range(200):                     # until the sender has created the stream
            c = http.client.HTTPConnection("127.0.0.1", port)
            c.request("GET", "/live/t.ts")
            r = c.getresponse()
            if r.status == 200:
                store[key] = r.read()
                return
            r.read()
            time.sleep(0.01)

    sender = threading.Thread(target=send)
    first = threading.Thread(target=view, args=(early, "early"))
    sender.start()
    time.sleep(0.05)
    first.start()
    half.wait(10)
    late: dict = {}
    second = threading.Thread(target=view, args=(late, "late"))
    second.start()
    for t in (sender, first, second):
        t.join(30)
    server.shutdown()
    original = aus_of_ts(ts)
    got_early, got_late = aus_of_ts(early["early"]), aus_of_ts(late["late"])
    assert got_early == original                                 # joined at the start: everything
    data = late["late"]
    pids = [((data[o + 1] & 0x1F) << 8) | data[o + 2] for o in (0, 188, 376)]
    assert pids[0] == 0 and data[376 + 5] & 0x40                 # PAT, PMT, then a keyframe packet
    k = len(original) - len(got_late)
    assert 0 < k < len(original) and sei.is_idr(got_late[0])     # joined later: from an IDR on
    assert got_late == original[k:]
