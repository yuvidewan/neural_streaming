"""Local test server for the WebGPU filter pages (docs/PLAN_hybrid.md, gates H2 and H3).

    python web/hybrid/serve.py [--port 8765] [--scratch C:/hybrid_scratch/web] [--results DIR]

Serves web/ at /, the scratch folder (test streams, raw frames) at /scratch/, and writes a
POST to /result?name=N into DIR/web_N.json (the page's measurements). Binds to 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).resolve().parents[1]


class Handler(SimpleHTTPRequestHandler):
    scratch: Path
    results: Path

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

    def do_POST(self) -> None:
        url = urlparse(self.path)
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
        self.end_headers()
        self.wfile.write(b"ok")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scratch", type=Path, default=Path("C:/hybrid_scratch/web"))
    parser.add_argument("--results", type=Path,
                        default=WEB.parent / "outputs" / "p18_hybrid_phase1")
    args = parser.parse_args()
    Handler.scratch = args.scratch
    Handler.results = args.results
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 functools.partial(Handler, directory=str(WEB)))
    print(f"serving {WEB} on http://127.0.0.1:{args.port}/ (scratch {args.scratch})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
