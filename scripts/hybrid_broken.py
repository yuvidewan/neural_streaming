"""Broken streams (docs/PLAN_hybrid.md, 2026-12-24, R20): make the damaged streams, send them, judge.

    python scripts/hybrid_broken.py small      # broken_small.ts, broken_other.ts and broken_corrections.ts (with
        corrections: docs/PLAN_more_savings.md, step 2b) for web/hybrid/broken.html
    python scripts/hybrid_broken.py long [SEED]       # broken_720p.ts: 14 kinds of damage, 5 s undamaged between them
    python scripts/hybrid_broken.py send       # sends it to the relay as a live sender would, for
        player.html?live=/live/broken.ts&wait=60&seconds=100&name=broken_live_...
    python scripts/hybrid_broken.py damaged NAME rtx|intel     # it in Chrome on that chip, live and as a file, sound on
        the laptop's speakers (server, page and sender; 4 min); reports web_NAME_live_CHIP.json, web_NAME_file_CHIP.json
    python scripts/hybrid_broken.py undamaged NAME rtx|intel   # pass mark 6; hybrid_player_check.py and
        hybrid_plain_check.py --working judge its reports
    python scripts/hybrid_broken.py nothing OUT.json     # pass mark 4 in Chrome: videos with nothing playable
    python scripts/hybrid_broken.py relay COUNT SEED                      # pass mark 5: the relay's reader
    python scripts/hybrid_broken.py messages COUNT SEED  # docs/PLAN_more_savings.md, step 2b, pass mark 4:
        damaged side messages through the sender's and the player's reader, which must say the same
    python scripts/hybrid_broken.py streams STREAM.ts COUNT SEED OUT.json     # damaged copies of a short stream in
        C:/hybrid_scratch/web under Node (web/hybrid/broken_node.mjs): short processes, eight at a time, which
        all stop if the machine's memory gets short
    python scripts/hybrid_broken.py judge OUT.json web_NAME.json [...]    # pass mark 3, live and file

`long` records 116 s of the live sender first (1280x720, 30 frames/s, light v2), unless broken_live.264
is there.
"""

from __future__ import annotations

import http.client
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_live  # noqa: E402
from nvc.hybrid import sei  # noqa: E402

SCRATCH = Path("C:/hybrid_scratch/web")
CLIP = SCRATCH / "live_CityAlley_640x360.yuv"           # 640x360, 30 frames/s
FFMPEG = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]


LONG, PLAN = SCRATCH / "broken_720p.ts", SCRATCH / "broken_720p.json"
RECORDING = Path("C:/hybrid_scratch/h6/broken_live.264")
SENT = SCRATCH / "broken_sent.json"
LATE_MS, NEAR_MS, NEAR_SHARE = 33.4, 7.0, 0.95       # as in hybrid_plain_check.py
PICTURE_S, SOUND_S = 1.5, 1.0                        # a keyframe interval plus 0.5 s; the sound


class Corrections:
    """Side messages with corrections (docs/PLAN_more_savings.md, step 2b), as a sender's could be: two
    new ones in 15 frames, again with every keyframe, some frames without it, 15 frames without any."""

    def __init__(self, version: int, features: int = 32, seed: int = 1) -> None:
        self.version, self.features, self.rng = version, features, np.random.default_rng(seed)
        self.number, self.data, self.last = 0, b"", None

    def __call__(self, i: int, key: bool, level: int, crc: int) -> bytes | None:
        from nvc.hybrid import correction as co
        new = i % 15 in (3, 8) and i // 15 != 2
        if new:
            q = np.zeros((self.features + 1, 24), np.int64)
            some = self.rng.random(q.shape) < 0.05
            q[some] = self.rng.integers(-9, 10, int(some.sum()))
            self.number, self.data = self.number % 127 + 1, co.encode(q, int(self.rng.integers(0, 12)))
        elif key and i // 15 == 2:
            self.data = b""
        uses = bool(self.data) and level != sei.OFF and i % 7 != 3
        state = (level, uses, self.number if uses else 0)
        if not (key or new or state != self.last):
            return None
        self.last = state
        data = self.data if key or new else b""
        return co.message(self.version, level, crc, self.number if uses else self.number + sei.LATER if data else 0, data)


def small(out: Path, w: int, h: int, frames: int, version: int, gop: int = 15, corrections: bool = False,
          source: tuple = ("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "640x360", "-r", "30", "-i", str(CLIP))) -> None:
    """A real clip encoded like the live sender's (no B-frames, a keyframe every 0.5 s), with true side
    messages (the CRC of each decoded picture; levels that change, some of them "off") and sound."""
    es = subprocess.run([*FFMPEG, *source, "-pix_fmt", "yuv420p", "-frames:v", str(frames), "-vf", f"scale={w}:{h}", "-c:v", "libx264", "-preset", "veryfast",
                         "-tune", "zerolatency", "-g", str(gop), "-crf", "12", "-f", "h264", "-"], capture_output=True, check=True).stdout
    yuv = subprocess.run([*FFMPEG, "-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         input=es, capture_output=True, check=True).stdout
    size, ys, cs = w * h * 3 // 2, w * h, w * h // 4
    split, sched, aus, corrected = sei.AccessUnitSplitter(), sei.SideSchedule(), [], Corrections(version)
    for i, au in enumerate(split.feed(es) + split.flush()):
        level = [4, 4, 9, 9, 9, 9, 15, 2][i // 3 % 8]
        f, key = np.frombuffer(yuv, np.uint8, size, i * size), sei.is_idr(au)
        crc = sei.frame_crc(f[:ys], f[ys:ys + cs], f[ys + cs:])
        msg = (corrected(i, key, level, crc) if corrections else sei.sei_nal(version, level, crc) if sched.due(key, level) else None)
        if msg is not None:
            au = sei.insert(au, msg)
        aus.append(au)
    if len(aus) != frames:
        raise RuntimeError(f"{len(aus)} pictures, not {frames}")
    raw = out.with_suffix(".264")
    raw.write_bytes(b"".join(aus))
    subprocess.run([sys.executable, "scripts/hybrid_live.py", "mux", "--video", str(raw), "--out", str(out), "--audio", "beeps"], check=True)
    print(f"{out}: {frames} pictures of {w}x{h}, {out.stat().st_size} bytes")


def sender(name: str, seconds: int, *more: str) -> list[str]:
    import hybrid_plain_runs as runs
    runs.colour_clip()
    return [sys.executable, "scripts/hybrid_live.py", "run", "--name", name, "--seconds", str(seconds), *more, "--width", "1280", "--height", "720",
            "--value", "3000", "--sources", *[str(x) for c in runs.CAMERA for x in (runs.COLOURS, c)]]


def long(seed: str = "1") -> None:
    if not RECORDING.is_file():
        subprocess.run(sender("broken_live", 116, "--unpaced"), check=True)
    source, other = SCRATCH / "broken_source.ts", SCRATCH / "broken_size.ts"
    subprocess.run([sys.executable, "scripts/hybrid_live.py", "mux", "--video", str(RECORDING), "--out", str(source),
                    "--audio", "beeps"], check=True)
    small(other, 640, 360, 60, 2, gop=30)
    for ts, seconds in ((source, 116), (other, 2)):      # one AAC frame per packet, as the live sender does
        packed = ts.replace(ts.with_suffix(".packed.ts"))
        subprocess.run([*FFMPEG, "-i", str(packed), "-f", "lavfi", "-i", hybrid_live.beeps(seconds), "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-muxdelay", "0", "-muxpreload", "0", "-f", "mpegts", str(ts)], check=True)
        packed.unlink()
    subprocess.run(["node", "web/hybrid/broken_make.mjs", str(source), str(other), str(LONG), str(PLAN), seed], check=True)


def nothing(out: Path) -> bool:
    import hybrid_h3 as h3
    whole = (SCRATCH / "broken_small.ts").read_bytes()
    page = Path("web/hybrid/player.html").read_bytes()
    for name, data in {"empty": b"", "random": random.Random(5).randbytes(300_000), "page": page, "cut": whole[:1000]}.items():
        (SCRATCH / f"nothing_{name}.ts").write_bytes(data)
    (SCRATCH / "nothing_random.264").write_bytes((SCRATCH / "nothing_random.ts").read_bytes())
    subprocess.run([*FFMPEG, "-i", str(SCRATCH / "broken_small.ts"), "-map", "0:a", "-c", "copy", "-f", "mpegts",
                    str(SCRATCH / "nothing_sound.ts")], check=True)
    server = subprocess.Popen([sys.executable, "web/hybrid/serve.py", "--results", str(h3.RESULTS)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    browser = subprocess.Popen([str(h3.CHROME), f"--user-data-dir={h3.CHROME_PROFILE}", *h3.CHROME_FLAGS, "--remote-debugging-port=9333", "--new-window", "about:blank"])
    try:
        r = subprocess.run(["node", "scripts/hybrid_nothing.mjs", "9333", str(SCRATCH)], capture_output=True, text=True, timeout=240)
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(browser.pid)], capture_output=True)
        server.kill()
        (h3.RESULTS / "web_nothing_page.json").unlink(missing_ok=True)      # the pages' own reports
    if r.returncode:
        raise SystemExit(r.stderr)
    got = json.loads(r.stdout)
    out.write_text(json.dumps(got, indent=1), encoding="utf-8")
    for x in got:
        print("ok    " if x["passed"] else "FAILED", x["case"], x["seconds"] and round(x["seconds"], 1), x["says"])
    return all(x["passed"] for x in got)


def send(name: str = "broken") -> None:
    data, plan = LONG.read_bytes(), json.loads(PLAN.read_text())
    c = http.client.HTTPConnection("127.0.0.1", 8765)
    c.putrequest("POST", f"/live/{name}")
    c.putheader("Transfer-Encoding", "chunked")
    c.endheaders()
    start = time.time()
    for t, a, b in plan["sends"]:
        time.sleep(max(0.0, start + t - time.time()))
        c.send(f"{b - a:x}\r\n".encode() + data[a:b] + b"\r\n")
    c.send(b"0\r\n\r\n")
    print("sent, answer", c.getresponse().status, flush=True)
    SENT.write_text(json.dumps({"start_ms": 1000 * start}))


def relay(count: int, seed: int, ts: bytes) -> dict:
    """Damaged pieces of a stream through the relay's reader, in random portions. It must not raise, and
    must point only at places inside what it holds."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web" / "hybrid"))
    from serve import PACKET, LiveStream
    rng, with_keyframes = random.Random(seed), 0
    n = len(ts) // PACKET
    for i in range(count):
        # the stream's start (its tables) and a piece from anywhere
        a = rng.randrange(max(1, n - 60))
        b = bytearray(ts[:6 * PACKET] + ts[a * PACKET:(a + rng.randrange(1, 60)) * PACKET])
        for _ in range(rng.choice((1, 3, 30))):
            kind, at = rng.randrange(6), rng.randrange(len(b))
            if kind == 0:
                b[at] = rng.randrange(256)
            elif kind == 1:                                              # headers and tables
                b[min(len(b) - 1, at - at % PACKET + rng.randrange(24))] = rng.randrange(256)
            elif kind == 2:
                del b[at:at + rng.randrange(1, 400)]
            elif kind == 3:
                b[at:at] = rng.randbytes(rng.randrange(1, 400))
            elif kind == 4:
                b[at:at + 8] = b"\xff" * 8
            else:
                b += b[at:at + PACKET]
            if not b:
                b = bytearray(b"G")
        s, o = LiveStream(), 0
        while o < len(b):
            step = rng.randrange(1, 4000)
            s.append(bytes(b[o:o + step]))
            o += step
        s.finish()
        if not (len(s.data) == len(b) and 0 <= s.scanned <= len(b) and all(0 <= k < len(b) and b[k] == 0x47 for k in s.keyframes)):
            raise AssertionError(f"input {i} of seed {seed}")
        with_keyframes += bool(s.keyframes)
    return {"inputs": count, "seed": seed, "with_keyframes": with_keyframes}


def message_units(count: int, seed: int):
    """`count` access units (keyframe or not, bytes) of a stream with corrections, most of them damaged."""
    from nvc.hybrid.correction import message
    rng = random.Random(seed)
    number, version = 1, 9
    for i in range(count):
        key = rng.random() < 0.1
        head = rng.choice((b"", sei.START + b"\x09\xf0")) + (sei.START + b"\x67" + rng.randbytes(12).replace(b"\0", b"a") if key else b"")
        au = head + sei.START + (b"\x65" if key else b"\x41") + rng.randbytes(rng.randrange(20, 300)).replace(b"\0", b"b")
        if rng.random() < 0.15:
            yield key, au
            continue
        data = b""
        if rng.random() < 0.4:
            number = number % 127 + 1
            data = bytes(rng.choice((0, 0, 1, rng.randrange(256))) for _ in range(rng.choice((1, 40, 300, 300, 4096 + rng.randrange(2)))))
        if rng.random() < 0.05:
            version = rng.randrange(16)
        ident = rng.choice((number, number, number, number + 128, 0, rng.randrange(256)))
        msg = message(version, rng.randrange(16), rng.randrange(1 << 32), ident, data) if rng.random() < 0.9 \
            else sei.sei_nal(version, rng.randrange(16), rng.randrange(1 << 32))
        b = bytearray(sei.insert(au, msg))
        at, kind = b.index(msg), rng.randrange(14)            # 7 and more: undamaged
        for _ in range(rng.choice((1, 1, 2, 5)) if kind < 7 else 0):
            k = min(len(b) - 1, at + rng.randrange(len(msg)) if rng.random() < 0.5 else at + rng.randrange(40))
            if kind == 0:
                b[k] ^= 1 << rng.randrange(8)
            elif kind == 1:
                b[k] = rng.randrange(256)
            elif kind == 2:
                b[k:k + 8] = rng.randbytes(8)
            elif kind == 3:
                del b[k:k + rng.randrange(1, 12)]
            elif kind == 4:
                b[k:k] = rng.randbytes(rng.randrange(1, 12))
            elif kind == 5:
                b[k:k] = b"\0" * rng.randrange(1, 4)
            else:                                            # cut off
                del b[max(k, 1):at + len(msg)]
        yield key, bytes(b)


def messages(count: int, seed: int) -> dict:
    import tempfile
    import zlib
    units, lines, tracker = bytearray(), [], sei.Tracker()
    got = {"units": count, "seed": seed, "exceptions": 0, "damaged": 0, "with_correction": 0, "unknown": 0}

    def text(d: bytes) -> str:
        return f"{len(d)}:{zlib.crc32(d)}"
    for key, au in message_units(count, seed):
        units += bytes([key]) + len(au).to_bytes(4, "big") + au
        try:
            s = sei.read_side(au)
            t = tracker.next(s, key)
        except Exception as err:  # noqa: BLE001
            got["exceptions"] += 1
            lines.append(f"threw {err!r}")
            continue
        got["damaged"] += s is sei.DAMAGED
        got["with_correction"] += t is not None and bool(t.data)
        got["unknown"] += t is not None and t.unknown
        lines.append(("none" if s is None else "damaged" if s is sei.DAMAGED else f"{s.version} {s.level} {s.crc} {s.ident} {text(s.data)}")
                     + " | " + ("none" if t is None else f"{t.version} {t.level} {t.ident} {text(t.data)} {int(t.unknown)}"))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "units.bin"
        path.write_bytes(units)
        js = subprocess.run(["node", str(Path(__file__).resolve().parents[1] / "web" / "hybrid" / "messages_node.mjs"), str(path)],
                            capture_output=True, text=True, check=True).stdout.split("\n")
    got["exceptions"] += sum(x.startswith("threw") for x in js)
    wrong = [(i, a, b) for i, (a, b) in enumerate(zip(lines, js)) if a != b]
    return got | {"differ": len(wrong) + abs(len(lines) - len(js)), "first": wrong[:3]}


def chrome(pages: dict[str, str], chip: str = "rtx", senders: tuple = ()) -> bool:
    """Opens each page (name -> query) in Chrome on that chip, one after the other, with its sound on the
    laptop's speakers; every one must post its report. `senders` are started 8 s after the first."""
    import hybrid_h3 as h3
    low = chip == "intel"
    if low:
        h3.CHROME_FLAGS = ["--force-low-power-gpu", *(f for f in h3.CHROME_FLAGS if f != "--force-high-performance-gpu")]
    server = subprocess.Popen([sys.executable, "web/hybrid/serve.py", "--results", str(h3.RESULTS)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    helpers = []
    try:
        time.sleep(1.5)
        for s in senders:
            threading.Timer(8, lambda s=s: helpers.append(subprocess.Popen(s))).start()
        ok = True
        for name, query in pages.items():
            helpers.append(subprocess.Popen(["node", "scripts/hybrid_chrome_sound.mjs", "9333",
                                             f"http://127.0.0.1:8765/hybrid/player.html?{query}&name={name}{'&power=low-power' if low else ''}", "130"]))
            done = h3.run_chrome(name, 135, "about:blank", flags=("--autoplay-policy=no-user-gesture-required", "--remote-debugging-port=9333"))
            print(name, "posted" if done else "NO RESULT", flush=True)
            ok &= done
        return ok
    finally:
        for h in helpers:
            h.kill()
        server.kill()


FILE = "decoder=software&stream=/scratch/"


def damaged(name: str, chip: str) -> bool:
    me = [sys.executable, "scripts/hybrid_broken.py"]
    return (chrome({f"{name}_live_{chip}": "live=/live/broken.ts&buffer=300&wait=60"}, chip, ([*me, "send"],))
            and chrome({f"{name}_file_{chip}": f"{FILE}broken_720p.ts&seconds=98"}, chip))


def undamaged(name: str, chip: str) -> bool:
    """Pass mark 6: the exact reference's streams, and 16 s of the working filter live and as a file."""
    live = sender(f"{name}_sender", 30, "--live", "http://127.0.0.1:8765/live/plain", "--audio", "beeps")
    return (chrome({f"{name}_works_live_{chip}": "live=/live/plain.ts&buffer=300&wait=60&seconds=16&beeps=1&check=1"}, chip, (live,))
            and chrome({f"{name}_works_file_{chip}": f"{FILE}snd_file_colours_720p.ts&seconds=12&check=1",
                        f"{name}_exact_light_{chip}": f"{FILE}player_light_720p.ts&mode=verify",
                        f"{name}_exact_camera_{chip}": f"{FILE}player_pilot_1080p_tampered.ts&mode=verify"}, chip))


def judge(r: dict, plan: dict, start_ms: float) -> dict:
    """After every damage: how long until every picture is there, on time and filtered (`picture_s`), and
    whether the sound was with the picture from 1 s on. Live, a picture is placed by when it arrived; in a
    file by its place in the stream."""
    if r.get("error"):
        return {"passed": False, "error": r["error"]}
    live = r["mode"] == "live"
    rows = [dict(x, t=(x["arrival"] - start_ms) / 1000 if live else x["pts"] / 90000) for x in r["frames"]]
    ends = [w["from"] for w in plan["windows"][1:]] + [plan["frames"] / 30]
    out, step = [], 1 / 30
    for w, until in zip(plan["windows"], ends):
        # a picture is complete when the next one begins, and the last ones of a file have no successor
        mine = [x for x in rows if w["to"] <= x["t"] < until - 0.1]
        bad = [w["to"]]
        for x, y in zip(mine, mine[1:]):
            if abs((y["pts"] - x["pts"]) / 90000 - step) > step / 10:
                bad.append(y["t"])
        for x in mine:
            if x.get("broken") or not x.get("screen") or x["drawn"] - x["due"] > LATE_MS or (x["level"] not in (None, 15) and x["shown"] != "filter"):
                bad.append(x["t"])
        there = len([x for x in mine if x["t"] >= w["to"] + PICTURE_S])
        filtered = sum(x["shown"] == "filter" for x in mine if x["t"] >= w["to"] + PICTURE_S)
        should = sum(v != 15 for v in plan["levels"][round((w["to"] + PICTURE_S) * 30):round((until - 0.1) * 30)])   # the undamaged stream's
        due = round((until - 0.1 - w["to"] - PICTURE_S) / step)
        sound = [x.get("after_sound_ms") for x in mine if x["t"] >= w["to"] + SOUND_S]
        near = sum(s is not None and abs(s) <= NEAR_MS for s in sound) / max(1, len(sound)) if live else None
        out.append({"kind": w["kind"], "picture_s": round(max(bad) - w["to"], 3), "pictures_after": there, "pictures_due": due,
                    "filtered": filtered, "filtered_due": should, "bad_during": sum(1 for x in rows if w["from"] <= x["t"] < w["to"] and (x["shown"] != "filter" or x.get("broken"))) if live else None,
                    "near_their_sound": near,
                    "passed": max(bad) - w["to"] <= PICTURE_S and abs(there - due) <= 2 and abs(filtered - should) <= 2 and (near is None or near >= NEAR_SHARE)})
    to_the_end = bool(rows) and max(x["t"] for x in rows) >= plan["frames"] / 30 - 0.5
    return {"passed": all(x["passed"] for x in out) and to_the_end and not r.get("errors"), "to_the_end": to_the_end,
            "errors": r.get("errors"), "pictures": len(rows), "late": r["counts"]["late"], "damage": r.get("damage"),
            "gpu": r.get("gpu"), "no_filter": r.get("no_filter"), "after": out}


def streams(name: str, count: int, seed: int, out: Path, parallel: int = 8, each: int = 2100) -> dict:
    """`count` damaged streams (rounded up to whole processes) from case number `seed` on; the sum of all reports."""
    import psutil
    starts, running, reports, started = list(range(seed, seed + count, each)), {}, [], time.time()
    head = {"stream": name, "seeds": [seed, starts[-1] + each]}
    try:
        while starts or running:
            if psutil.virtual_memory().available < 2 << 30:
                raise MemoryError(f"less than 2 GB free after {len(reports)} of {len(reports) + len(running) + len(starts)} processes")
            while starts and len(running) < parallel:
                at = starts.pop(0)
                part = out.with_name(f"{out.stem}_part_{at}.json")
                with part.open("wb") as f:
                    running[at] = (part, subprocess.Popen(["node", "web/hybrid/broken_node.mjs", str(SCRATCH / name), str(at), str(each),
                                                           str(SCRATCH / "broken_other.ts")], stdout=f))
            time.sleep(0.5)
            for at, (part, p) in list(running.items()):
                if p.poll() is None:
                    continue
                del running[at]
                if p.returncode:
                    raise RuntimeError(f"the cases from {at} on ended with {p.returncode}")
                reports.append(json.loads(part.read_text(encoding="utf-8")))
                part.unlink()
                bad = sum(len(r[k]["failures"]) for r in reports for k in ("exact", "picky", "failing"))
                print(f"{len(reports) * each} streams, {bad} failures, {time.time() - started:.0f} s, "
                      f"{psutil.virtual_memory().available >> 20} MB free", flush=True)
    finally:
        for part, p in running.values():
            p.kill()
            p.wait()
            part.unlink()
    total: dict = {}
    for r in reports:
        for part in ("exact", "picky", "failing"):
            t = total.setdefault(part, {})
            for k, v in r[part].items():
                if k == "held":
                    t[k] = max(t.get(k, 0), v)
                elif k == "kinds":
                    for kind, x in v.items():
                        y = t.setdefault(k, {}).setdefault(kind, dict.fromkeys(x, 0))
                        for a in x:
                            y[a] += x[a]
                else:
                    t[k] = t[k] + v if k in t else v
    out.write_text(json.dumps({**head, **total}, indent=1), encoding="utf-8")
    return total


def main() -> int:
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "small":
        small(SCRATCH / "broken_small.ts", 320, 180, 75, 2)
        small(SCRATCH / "broken_other.ts", 256, 144, 20, 2)
        small(SCRATCH / "broken_corrections.ts", 320, 180, 75, 2, corrections=True)
    elif what == "long":
        long(*sys.argv[2:3])
    elif what in ("damaged", "undamaged") and len(sys.argv) == 4 and sys.argv[3] in ("rtx", "intel"):
        return 0 if {"damaged": damaged, "undamaged": undamaged}[what](*sys.argv[2:]) else 1
    elif what == "nothing" and len(sys.argv) == 3:
        return 0 if nothing(Path(sys.argv[2])) else 1
    elif what == "send":
        send()
    elif what == "relay" and len(sys.argv) == 4:
        print(json.dumps(relay(int(sys.argv[2]), int(sys.argv[3]), (SCRATCH / "broken_small.ts").read_bytes())))
    elif what == "messages" and len(sys.argv) == 4:
        got = messages(int(sys.argv[2]), int(sys.argv[3]))
        print(json.dumps(got))
        return 1 if got["exceptions"] or got["differ"] else 0
    elif what == "streams" and len(sys.argv) == 6:
        got = streams(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
        for part, r in got.items():
            print(part, json.dumps({k: v for k, v in r.items() if k != "kinds"}))
        return 1 if any(r["failures"] or r["unfinished"] for r in got.values()) else 0
    elif what == "judge" and len(sys.argv) > 3:
        plan, start = json.loads(PLAN.read_text()), json.loads(SENT.read_text())["start_ms"]
        got = {Path(p).stem.removeprefix("web_"): judge(json.loads(Path(p).read_text(encoding="utf-8")), plan, start) for p in sys.argv[3:]}
        Path(sys.argv[2]).write_text(json.dumps(got, indent=1), encoding="utf-8")
        for name, v in got.items():
            print("PASSED" if v["passed"] else "FAILED", name, {k: x for k, x in v.items() if k not in ("passed", "after")})
            for x in v.get("after", []):
                print("   ", "ok    " if x["passed"] else "FAILED", x["kind"], {k: y for k, y in x.items() if k not in ("kind", "passed")})
        return 0 if all(v["passed"] for v in got.values()) else 1
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
