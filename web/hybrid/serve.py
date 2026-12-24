"""Local test server for the WebGPU filter pages (docs/PLAN_hybrid.md, gates H2 and H3) and the
live relay for the player (phase 3, live input).

    python web/hybrid/serve.py [--port 8765] [--scratch C:/hybrid_scratch/web] [--results DIR]

Serves web/ at /, the scratch folder (test streams, raw frames) at /scratch/, and writes a
POST to /result?name=N into DIR/web_N.json (the page's measurements). Binds to 127.0.0.1 only.

Live relay: a sender streams MPEG-TS into POST /live/<name> (chunked); a viewer reads
GET /live/<name>.ts (chunked): first the stream's latest PAT and PMT, then everything from the
start of the last video keyframe (the muxer's random_access_indicator on the video PID), then the
stream as it arrives, until the sender ends. A viewer can join at any time and decode at once.
GET /clock is this machine's time, for a viewer on another machine (scripts/hybrid_live_check.py).

    python web/hybrid/serve.py ... --lan 192.168.1.8 [--lan-port 8443] [--lan-page "live=..."]

--lan also opens an encrypted port on that address for a second device on the same network
(browsers give WebGPU and WebCodecs only to HTTPS pages there). It prints the link to open there:
https://<address>:<port>/?key=<random key>, which leads to the player with the --lan-page query. Without
the key it answers nothing but 403. With it: the player's own files, live streams and the clock,
and the player's report if its name starts with "lan_". Sending a stream, the scratch folder and
all the rest stay on this machine. The certificate is made for the run (openssl), so the browser
warns that it does not know it.
"""

from __future__ import annotations

import argparse
import functools
import hmac
import json
import re
import secrets
import ssl
import subprocess
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).resolve().parents[1]
PACKET = 188


def table_ok(section: bytes) -> bool:
    """Whether an MPEG-TS table's own CRC is right (over the whole section it gives 0)."""
    crc = 0xFFFFFFFF
    for b in section:
        crc ^= b << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7 if crc & 0x80000000 else crc << 1) & 0xFFFFFFFF
    return crc == 0


class LiveStream:
    """One live MPEG-TS stream held in memory, with where its keyframes start. When it holds more than
    KEEP bytes, the older half goes. All places count from the start of `data`; `gone` bytes were
    dropped before it."""

    KEEP = 128 << 20

    def __init__(self) -> None:
        self.data = bytearray()
        self.gone = 0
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
            if pid in (0, self.pmt_pid) and pusi and afc & 1 and p < o + PACKET:
                s = p + 1 + d[p]
                if s + 12 > o + PACKET:
                    continue
                end = s + 3 + (((d[s + 1] & 0x0F) << 8) | d[s + 2])
                # a damaged table must not send the viewers to another stream
                if d[s] != (0 if pid == 0 else 2) or not s + 12 <= end <= o + PACKET or not table_ok(d[s:end]):
                    continue
                if pid == 0:
                    self.pat = bytes(d[o:o + PACKET])
                    self.pmt_pid = ((d[s + 10] & 0x1F) << 8) | d[s + 11]
                    continue
                self.pmt = bytes(d[o:o + PACKET])
                j = s + 12 + (((d[s + 10] & 0x0F) << 8) | d[s + 11])
                while j + 5 <= end - 4:
                    if d[j] == 0x1B:
                        self.video_pid = ((d[j + 1] & 0x1F) << 8) | d[j + 2]
                        break
                    j += 5 + (((d[j + 3] & 0x0F) << 8) | d[j + 4])
            elif pid == self.video_pid and pusi and afc & 2 and d[o + 4] > 0 and d[o + 5] & 0x40:
                self.keyframes.append(o)

    def append(self, chunk: bytes) -> None:
        with self.cond:
            self.data += chunk
            self._scan()
            if len(self.data) > self.KEEP:
                half = len(self.data) - self.KEEP // 2
                cut = next((k for k in self.keyframes if k >= half), self.scanned)
                del self.data[:cut]
                self.gone += cut
                self.scanned -= cut
                self.keyframes = [k - cut for k in self.keyframes if k >= cut]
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
    disable_nagle_algorithm = True       # small live chunks go out at once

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

    def _answer(self, code: int, body: bytes = b"", **headers: str) -> None:
        self.send_response(code)
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if urlparse(self.path).path == "/clock":
            self._answer(200, json.dumps({"ms": time.time() * 1000}).encode(), Content_Type="application/json")
            return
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
                head = (s.pat or b"") + (s.pmt or b"") if start > 0 or s.gone else b""
                pos = s.gone + start
            if head:
                chunk(head)
            while True:
                with s.cond:
                    while pos - s.gone >= s.scanned and not s.done:
                        s.cond.wait()
                    if pos < s.gone:     # this viewer is too slow: on to the newest keyframe
                        pos = s.gone + (s.keyframes[-1] if s.keyframes else 0)
                    end = s.scanned if not s.done else len(s.data)
                    data = bytes(s.data[pos - s.gone:end])
                    finished = s.done and end >= len(s.data)
                    pos = s.gone + end
                if data:
                    chunk(data)
                if finished:
                    break
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (ConnectionError, OSError):
            pass                         # the viewer left
        self.close_connection = True

    def _length(self) -> int:
        length = self.headers.get("Content-Length", "0").strip()
        if not re.fullmatch(r"[0-9]{1,15}", length):
            raise ValueError("a length that is not a number")
        return int(length)

    def _bad(self, why: str) -> None:
        """Answers a request that makes no sense and closes its connection; the server goes on."""
        self.close_connection = True     # what follows must not be taken for the next request
        try:
            self._answer(400, why.encode(), Connection="close")
        except OSError:
            pass                         # nobody is there any more

    def _read_body(self):
        """The request body in pieces, chunked or with a Content-Length; ValueError if it is malformed."""
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            while True:
                line = self.rfile.readline(1024).split(b";")[0].strip()
                if not re.fullmatch(rb"[0-9A-Fa-f]{1,7}", line):     # up to 256 MB
                    raise ValueError("a chunk without a size")
                size = int(line, 16)
                if size == 0:
                    self.rfile.readline(1024)
                    return
                yield self.rfile.read(size)
                if self.rfile.readline(1024) not in (b"\r\n", b"\n"):
                    raise ValueError("a chunk that does not end where it says")
        else:
            left = self._length()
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
            except ValueError as e:
                self._bad(str(e))
                return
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
        try:
            length = self._length()
            if length > 64 * 1024 * 1024:
                self.send_error(413)
                return
            body = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):
            self._bad("not a report")
            return
        self.results.mkdir(parents=True, exist_ok=True)
        (self.results / f"web_{name}.json").write_text(json.dumps(body, indent=1),
                                                       encoding="utf-8")
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


class LanHandler(Handler):
    """What a second device may do, once it has opened the link with the key."""

    key = ""
    landing = "/hybrid/player.html"
    timeout = 120                        # a silent connection is dropped
    FILES = re.compile(r"/hybrid/(player\.html|(player|source|mp4|filter|correction|sei|ts|intake|livesound|plain)\.js|models\.json"
                       r"|model(_[a-z0-9_]+)?/filter\.(json|bin))|/live/[A-Za-z0-9_.-]{1,64}\.ts|/clock")
    MAX_REPORT = 8 * 1024 * 1024

    def _known(self) -> bool:
        cookies = dict(c.strip().partition("=")[::2] for c in (self.headers.get("Cookie") or "").split(";"))
        return bool(self.key) and hmac.compare_digest(cookies.get("key", "").encode(), self.key.encode())

    def _refuse(self, code: int) -> None:
        self.close_connection = True     # an unread body must not be taken for the next request
        self._answer(code, Connection="close")

    def do_GET(self) -> None:
        url = urlparse(self.path)
        given = parse_qs(url.query).get("key", [""])[0]
        if url.path == "/" and self.key and hmac.compare_digest(given.encode(), self.key.encode()):
            self._answer(303, Location=self.landing,
                         Set_Cookie=f"key={self.key}; Path=/; Max-Age=7200; Secure; HttpOnly; SameSite=Strict")
        elif not self._known():
            self._refuse(403)
        elif not self.FILES.fullmatch(url.path):
            self._refuse(404)
        else:
            super().do_GET()

    def do_HEAD(self) -> None:
        self._refuse(405)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        length = self.headers.get("Content-Length", "")
        if not self._known():
            self._refuse(403)
        elif (url.path != "/result" or not parse_qs(url.query).get("name", [""])[0].startswith("lan_")
              or not length.isdecimal() or int(length) > self.MAX_REPORT):
            self._refuse(400)
        else:
            super().do_POST()

    def log_message(self, fmt, *args) -> None:      # who came, without the key
        line = re.sub(r"key=[^\s&\"]*", "key=...", fmt % args)
        print(f"[{time.strftime('%H:%M:%S')}] {self.client_address[0]} {line}", flush=True)


def make_certificate(folder: Path, address: str, days: int = 2) -> tuple[Path, Path]:
    """A certificate for `address`, signed by itself, and its key."""
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                    "-nodes", "-keyout", str(key), "-out", str(cert), "-days", str(days),
                    "-subj", "/CN=hybrid player test", "-addext", f"subjectAltName=IP:{address}"],
                   check=True, capture_output=True)
    return cert, key


def make_lan_server(address: str, port: int, cert: Path, cert_key: Path, results: Path, key: str,
                    landing: str = LanHandler.landing) -> ThreadingHTTPServer:
    if len(key) < 8:
        raise ValueError("the key is too short")
    handler = type("KeyedLanHandler", (LanHandler,), {"key": key, "landing": landing, "results": results})
    server = ThreadingHTTPServer((address, port), functools.partial(handler, directory=str(WEB)))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, cert_key)
    # the handshake happens in the connection's own thread, so a silent caller blocks nobody
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    return server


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
    parser.add_argument("--lan", metavar="ADDRESS",
                        help="also serve the player and live streams, encrypted and with a key, on this address")
    parser.add_argument("--lan-port", type=int, default=8443)
    parser.add_argument("--lan-page", default="", help="the player's query for a device that opens the link")
    args = parser.parse_args()
    server = make_server(args.port, args.scratch, args.results)
    if args.lan:
        key = secrets.token_hex(6)
        with tempfile.TemporaryDirectory() as folder:
            cert, cert_key = make_certificate(Path(folder), args.lan)
            lan = make_lan_server(args.lan, args.lan_port, cert, cert_key, args.results, key,
                                  LanHandler.landing + (f"?{args.lan_page}" if args.lan_page else ""))
        threading.Thread(target=lan.serve_forever, daemon=True).start()
        print(f"second device: https://{args.lan}:{args.lan_port}/?key={key}", flush=True)
    print(f"serving {WEB} on http://127.0.0.1:{args.port}/ (scratch {args.scratch})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
