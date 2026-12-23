"""One run of the real network test (docs/PLAN_hybrid.md, 2026-12-23): a second device on the same
Wi-Fi watches the stream this machine sends.

    python scripts/hybrid_lan_run.py --name lan_wifi720 --address 192.168.1.8 [--size 1080]

Opens the relay's encrypted port on that address and prints the link for the device, waits up to
45 minutes until the device's page asks for the stream, sends 100 s with test beeps, waits for the
device's report, closes the port, and judges the run by the plan's bars. Exit code 2: no device
came. Windows asks once whether Python may accept connections; until that is answered it blocks
them. The report's name must start with "lan_".
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "outputs" / "p20_hybrid_phase3"
SMALL = Path("C:/hybrid_scratch/dev_v2/camera720")
WAIT_S = 2700


def say(*words) -> None:
    print(time.strftime("[%H:%M:%S]"), *words, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--address", required=True, help="this machine's address on the Wi-Fi")
    ap.add_argument("--size", choices=["720", "1080"], default="720")
    args = ap.parse_args()
    sent, seen = RESULTS / f"{args.name}.json", RESULTS / f"web_{args.name}.json"
    if not args.name.startswith("lan_") or sent.exists() or seen.exists():
        raise SystemExit("the name must start with lan_ and be new")
    page = f"live=/live/{args.name}.ts&buffer=300&seconds=90&beeps=1&wait={WAIT_S}&clock=1&name={args.name}"
    server = subprocess.Popen([sys.executable, "-u", "web/hybrid/serve.py", "--results", str(RESULTS),
                               "--lan", args.address, "--lan-page", page],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ready = threading.Event()

    def follow() -> None:
        for line in server.stdout:
            asked = re.match(r'\[\S+\] (\S+) "GET /live/\S+ \S+ 404', line)
            if asked and asked[1] != args.address and not ready.is_set():
                say("device ready:", asked[1])
                ready.set()
            if "/live/" not in line and "/clock" not in line and "message Not Found" not in line:
                print(line, end="", flush=True)
    threading.Thread(target=follow, daemon=True).start()
    try:
        say("waiting for the second device")
        if not ready.wait(WAIT_S):
            say("no device came")
            return 2
        time.sleep(10)                               # time to click the page for sound
        size = ["--width", "1280", "--height", "720", "--value", "3000", "--sources",
                *[str(SMALL / f"{v}_1280x720_50fps_96f.yuv")
                  for v in ("CityAlley", "FlowerKids", "RaceNight", "SunBath")]] if args.size == "720" else []
        subprocess.run([sys.executable, "scripts/hybrid_live.py", "run", "--name", args.name, "--seconds", "100",
                        "--live", f"http://127.0.0.1:8765/live/{args.name}", "--audio", "beeps", *size], check=True)
        end = time.time() + 60
        while not seen.exists() and time.time() < end:
            time.sleep(1)
        time.sleep(2)                                # until it is written
    finally:
        server.kill()
        server.wait()
        say("server stopped, port closed")
    if not seen.exists():
        say("the device sent no report")
        return 1
    return subprocess.run([sys.executable, "scripts/hybrid_live_check.py", "--sender", str(sent), "--player", str(seen),
                           "--out", str(RESULTS / f"{args.name}_e2e.json"), "--network"]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
