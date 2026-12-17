"""Local test server for the WebGPU filter pages (docs/PLAN_hybrid.md, gates H2 and H3) and the
live relay for the player (phase 3, live input).

    python web/hybrid/serve.py [--port 8765] [--scratch C:/hybrid_scratch/web] [--results DIR]

Serves web/ at /, the scratch folder (test streams, raw frames) at /scratch/, and writes a
POST to /result?name=N into DIR/web_N.json (the page's measurements). Binds to 127.0.0.1 only.

Live relay: a sender streams MPEG-TS into POST /live/<name> (chunked); a viewer reads
GET /live/<name>.ts (chunked): first the stream's latest PAT and PMT, then everything from the
start of the last video keyframe (the muxer's random_access_indicator on the video PID), then the
stream as it arrives, until the sender ends. A viewer can join at any time and decode at once.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).resolve().parents[1]
PACKET = 188


class LiveStream:
    """One live MPEG-TS stream held in memory, with where its keyframes start."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.scanned = 0                 # bytes looked at, whole packets only
        self.pat = self.pmt = None       # the latest PAT and PMT packets
        self.pmt_pid = -1
        self.video_pid = -1
        self.keyframes: list[int] = []   # byte offsets of the packets that start a keyframe
        self.done = False
        self.cond = threading.Condition()

    def _scan(self) -> None:
        d = self.data
        while self.scanned + PACKET <= len(d):
            o = self.scanned
            self.scanned += PACKET
            if d[o] != 0x47:             # lost sync: look for the next packet start
                n = d.find(b"\x47", o + 1)
                self.scanned = len(d) - len(d) % PACKET if n < 0 else n
                continue
            pid = ((d[o + 1] & 0x1F) << 8) | d[o + 2]
            pusi = bool(d[o + 1] & 0x40)
            afc = (d[o + 3] >> 4) & 3
            p = o + 4 + (1 + d[o + 4] if afc & 2 else 0)
            if pid == 0 and pusi and afc & 1 and p < o + PACKET:
                self.pat = bytes(d[o:o + PACKET])
                s = p + 1 + d[p]
                if s + 12 <= o + PACKET:
                    self.pmt_pid = ((d[s + 10] & 0x1F) << 8) | d[s + 11]
            elif pid == self.pmt_pid and pusi and afc & 1 and p < o + PACKET:
                self.pmt = bytes(d[o:o + PACKET])
                s = p + 1 + d[p]
                if s + 12 <= o + PACKET:
                    info = ((d[s + 10] & 0x0F) << 8) | d[s + 11]
                    j = s + 12 + info
                    end = min(s + 3 + (((d[s + 1] & 0x0F) << 8) | d[s + 2]) - 4, o + PACKET)
                    while j + 5 <= end:
                        if d[j] == 0x1B and self.video_pid < 0:
                            self.video_pid = ((d[j + 1] & 0x1F) << 8) | d[j + 2]
                        j += 5 + (((d[j + 3] & 0x0F) << 8) | d[j + 4])
            elif pid == self.video_pid and pusi and afc & 2 and d[o + 4] > 0 and d[o + 5] & 0x40:
                self.keyframes.append(o)

    def append(self, chunk: bytes) -> None:
        with self.cond:
            self.data += chunk
            self._scan()
            self.cond.notify_all()

    def finish(self) -> None:
        with self.cond:
            self.done = True
            self.cond.notify_all()


class Handler(SimpleHTTPRequestHandler):
    scratch: Path
    results: Path
    live: dict[str, LiveStream] = {}
    live_lock = threading.Lock()
    protocol_version = "HTTP/1.1"

    def translate_path(self, path: str) -> str:
        url = urlparse(path).path
        if url.startswith("/scratch/"):
            target = (self.scratch / url[len("/scratch/"):]).resolve()
            if self.scratch.resolve() not in target.parents and target != self.scratch.resolve():
                return str(self.scratch / "__denied__")
            return str(target)
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args) -> None:   # keep live streaming quiet
        if "/live/" not in (self.path or ""):
            super().log_message(fmt, *args)

    def _stream(self, name: str, create: bool = False) -> LiveStream | None:
        with self.live_lock:
            if create:
                self.live[name] = LiveStream()
            return self.live.get(name)

    def do_GET(self) -> None:
        m = re.fullmatch(r"/live/([A-Za-z0-9_.-]{1,64})\.ts", urlparse(self.path).path)
        if not m:
            return super().do_GET()
        s = self._stream(m.group(1))
        if s is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "video/mp2t")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def chunk(b: bytes) -> None:
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            self.wfile.flush()

        try:
            with s.cond:
                while not s.keyframes and not s.done:
                    s.cond.wait()
                start = s.keyframes[-1] if s.keyframes else 0
                head = (s.pat or b"") + (s.pmt or b"") if start > 0 else b""
            if head:
                chunk(head)
            pos = start
            while True:
                with s.cond:
                    while pos >= s.scanned and not s.done:
                        s.cond.wait()
                    end = s.scanned if not s.done else len(s.data)
                    data = bytes(s.data[pos:end])
                    finished = s.done and end >= len(s.data)
                if data:
                    chunk(data)
                    pos = end
                if finished:
                    break
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (ConnectionError, OSError):
            pass                         # the viewer left
        self.close_connection = True

    def _read_body(self):
        """The request body in pieces, chunked or with a Content-Length."""
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            while True:
                size = int(self.rfile.readline().strip().split(b";")[0], 16)
                if size == 0:
                    self.rfile.readline()
                    return
                yield self.rfile.read(size)
                self.rfile.readline()
        else:
            left = int(self.headers.get("Content-Length", "0"))
            while left > 0:
                b = self.rfile.read(min(left, 1 << 16))
                if not b:
                    return
                left -= len(b)
                yield b

    def do_POST(self) -> None:
        url = urlparse(self.path)
        m = re.fullmatch(r"/live/([A-Za-z0-9_.-]{1,64})", url.path)
        if m:
            s = self._stream(m.group(1), create=True)
            try:
                for b in self._read_body():
                    s.append(b)
            finally:
                s.finish()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        name = parse_qs(url.query).get("name", [""])[0]
        if url.path != "/result" or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name):
            self.send_error(400)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > 64 * 1024 * 1024:
            self.send_error(413)
            return
        body = json.loads(self.rfile.read(length))
        self.results.mkdir(parents=True, exist_ok=True)
        (self.results / f"web_{name}.json").write_text(json.dumps(body, indent=1),
                                                       encoding="utf-8")
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


def make_server(port: int, scratch: Path, results: Path) -> ThreadingHTTPServer:
    Handler.scratch = scratch
    Handler.results = results
    return ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(WEB)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scratch", type=Path, default=Path("C:/hybrid_scratch/web"))
    parser.add_argument("--results", type=Path,
                        default=WEB.parent / "outputs" / "p18_hybrid_phase1")
    args = parser.parse_args()
    server = make_server(args.port, args.scratch, args.results)
    print(f"serving {WEB} on http://127.0.0.1:{args.port}/ (scratch {args.scratch})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
