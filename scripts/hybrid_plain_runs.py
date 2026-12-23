"""Run the player where the filter cannot run (docs/PLAN_hybrid.md, 2026-12-24), one browser at a
time, in Chrome on the RTX; hybrid_plain_check.py then judges the reports (web_plain_*.json).

    python scripts/hybrid_plain_runs.py live|file none,adapter,gpukill,works
    python scripts/hybrid_plain_runs.py sender 150     # only the stream, for pages opened by hand:
        http://127.0.0.1:8765/hybrid/player.html?live=/live/plain.ts&buffer=300&seconds=16&beeps=1&check=1&fail=lost:6&name=...

none: the browser deletes navigator.gpu before the page loads (this Chrome has no switch for it);
adapter: --disable-gpu; gpukill: the graphics process of this Chrome (its own profile) is ended in the
middle, and the time is kept in web_plain_killed.json; works: nothing is broken. `file` plays 12 s of
C:/hybrid_scratch/web/snd_file_colours_720p.ts (cut from a `live` run's stream, hybrid_live.py mux).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hybrid_h3 as h3  # noqa: E402

CLIPS = Path("C:/hybrid_scratch/dev_v2")
COLOURS = CLIPS / "colours_1280x720_50fps_96f.yuv"      # ffmpeg's testsrc2: strong colours for the check
CAMERA = [CLIPS / "camera720" / f"{v}_1280x720_50fps_96f.yuv" for v in ("CityAlley", "FlowerKids", "RaceNight", "SunBath")]
KILLED = h3.RESULTS / "web_plain_killed.json"
FLAGS = {"adapter": ("--disable-gpu",), "none": ("--remote-debugging-port=9333",)}
NO_WEBGPU = """
const [port, url] = process.argv.slice(1);
let tab = null;
for (let i = 0; i < 60 && !tab; i++) {
  try { tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page" && t.url === "about:blank"); } catch (e) { /* starting */ }
  if (!tab) await new Promise((r) => setTimeout(r, 250));
}
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r) => { ws.onopen = r; });
let id = 0;
const call = (method, params) => new Promise((r) => { const n = ++id; ws.addEventListener("message", (m) => { const d = JSON.parse(m.data); if (d.id === n) r(d); }); ws.send(JSON.stringify({ id: n, method, params })); });
await call("Page.enable", {});
await call("Page.addScriptToEvaluateOnNewDocument", { source: "delete Navigator.prototype.gpu;" });
await call("Page.navigate", { url });
await new Promise((r) => setTimeout(r, 1500));
console.log("navigator.gpu in the page:", (await call("Runtime.evaluate", { expression: "'gpu' in navigator" })).result.result.value);
setTimeout(() => process.exit(0), 26000);   // the script is in force while this connection is open
"""


def colour_clip() -> None:
    if not COLOURS.is_file():
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=50",
                        "-frames:v", "96", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                        "-f", "rawvideo", str(COLOURS)], check=True)


def sender(seconds: int) -> subprocess.Popen:
    colour_clip()
    p = subprocess.Popen([sys.executable, "scripts/hybrid_live.py", "run", "--name", "plain_live", "--seconds", str(seconds),
                          "--live", "http://127.0.0.1:8765/live/plain", "--audio", "beeps", "--width", "1280", "--height", "720",
                          "--value", "3000", "--sources", *[str(x) for clip in CAMERA for x in (COLOURS, clip)]])
    time.sleep(9)
    print(time.strftime("%H:%M:%S"), "sender is on", flush=True)
    return p


def kill_graphics(name: str, after: float) -> None:
    time.sleep(after)
    find = ("Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object { $_.CommandLine -like '*--type=gpu-process*' "
            f"-and $_.CommandLine -like '*{h3.CHROME_PROFILE.parent.name}*{h3.CHROME_PROFILE.name}*' }} | ForEach-Object {{ $_.ProcessId }}")
    pids = subprocess.run(["powershell", "-NoProfile", "-Command", find], capture_output=True, text=True).stdout.split()
    killed = json.loads(KILLED.read_text()) if KILLED.is_file() else {}
    killed[name] = 1000 * time.time()
    os.kill(int(pids[0]), signal.SIGTERM)                # ends it at once, without a helper program
    KILLED.write_text(json.dumps(killed))
    print("ended this Chrome's graphics process", pids, flush=True)


def case(kind: str, c: str) -> None:
    name = f"plain_{kind}_{c}"
    what = ("live=/live/plain.ts&buffer=300&seconds=16&beeps=1" if kind == "live"
            else "stream=/scratch/snd_file_colours_720p.ts&seconds=12&decoder=software")
    url = f"http://127.0.0.1:8765/hybrid/player.html?{what}&check=1&name={name}"
    if c == "gpukill":
        threading.Thread(target=kill_graphics, args=(name, 11 if kind == "live" else 7), daemon=True).start()
    if c == "none":
        subprocess.Popen(["node", "--input-type=module", "-e", NO_WEBGPU, "9333", url])
    ok = h3.run_chrome(name, 45, "about:blank" if c == "none" else url,
                       flags=("--autoplay-policy=no-user-gesture-required", *FLAGS.get(c, ())))
    print(time.strftime("%H:%M:%S"), name, "posted" if ok else "NO RESULT", flush=True)


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("live", "file", "sender"):
        print(__doc__)
        return 2
    kind, arg = sys.argv[1:]
    server = subprocess.Popen([sys.executable, "web/hybrid/serve.py", "--results", str(h3.RESULTS)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if kind == "sender":
            return sender(int(arg)).wait()
        cases = arg.split(",")
        s = sender(27 * len(cases) + 8) if kind == "live" else None
        for c in cases:
            case(kind, c)
        return s.wait() if s else 0
    finally:
        server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
