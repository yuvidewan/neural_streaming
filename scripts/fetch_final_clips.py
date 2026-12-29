"""Download and check the 7 real screen recordings and 10 game clips of the final test
(docs/PLAN_hybrid.md, amendment 1c part 1). The list is fixed there; nothing is picked here.

    python scripts/fetch_final_clips.py fetch      # resumes after a stop; finished files are kept
    python scripts/fetch_final_clips.py check      # size, header, 130 frames, MD5 where one is published
    python scripts/fetch_final_clips.py overlap    # are any frames also in the training data?

Clips go to C:/hybrid_scratch/final_test, results to outputs/p22_final_test. Only programs read the
clips: no picture is shown or saved, and nothing is encoded or scored before the one final run.

Overlap rule, fixed before the download. Every frame gets the 64-bit perceptual hash of
outputs/p12_audit2/c1_leakage.py and is compared with all 641,907 stored Vimeo-90K hashes, every DAVIS
frame and every generated screen frame used for training or development. A pair at 6 bits or less is a
candidate. If the other frame is on this laptop, the pair is a match when the two pictures, shrunk to
160x90 luma, correlate at 0.9 or more; a clip with a match is dropped. If it is not (the Vimeo chunks were
deleted), the candidate is listed and the user decides before any run. Mostly white screen pages can
share a hash by chance, which is why the hash alone drops nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = Path("C:/hybrid_scratch/final_test")
OUT = ROOT / "outputs" / "p22_final_test"
SITE = "https://media.xiph.org/video/"
AGENT = {"User-Agent": "research-dataset-fetch/1.0"}
FRAMES, FIRST = 130, 1781                      # the excerpt of the five long game files starts at frame 1781, counted from 0
LONG_HEAD, LONG_BYTES = b"YUV4MPEG2 W1920 H1080 F60:1 Ip A0:0 C420jpeg\n", 11_203_682_457
WORKERS, BLOCK, THRESHOLD, CORRELATION = 4, 1 << 20, 6, 0.9
SCREEN, SYN, TWITCH = "aomctc/test_set/b2_scc/", "aomctc/test_set/b1_syn/", "derf/twitch/y4m/"

# name: (group, address, bytes, width, height, frames per second, published MD5)
WHOLE = {
    "Debugging": ("screen", SCREEN + "Debugging_1920x1080_30fps_8bit_420.y4m", 404_352_840, 1920, 1080, 30, "894eebe772ff66c44e73ac6db5f64bc2"),
    "Spreadsheet": ("screen", SCREEN + "Spreadsheet_1920x1080_30fps_8bit_420_130f.y4m", 404_352_840, 1920, 1080, 30, "c8656a9bd40eb3493cbf8300faa5c5a7"),
    "Wikipedia": ("screen", SCREEN + "Wikipedia_1920x1080p30.y4m", 404_352_840, 1920, 1080, 30, "73f1a07a9205f4496f7dbd1b0cc3ab10"),
    "SceneComposition_1": ("screen", SCREEN + "SceneComposition_1.y4m", 404_352_840, 1920, 1080, 15, "40f97cbe8d890982af41e1d7b1bfbd39"),
    "SceneComposition_2": ("screen", SCREEN + "SceneComposition_2.y4m", 404_352_840, 1920, 1080, 15, "e543b3fca4620f31fc4e95f4c2964361"),
    "MobileDeviceScreenSharing": ("screen", SCREEN + "MobileDeviceScreenSharing.y4m", 466_667_040, 1078, 2220, 15, "360460f9c70fceaafac5ff024f8cdfa0"),
    "MissionControlClip3": ("screen", SCREEN + "MissionControlClip3_1920x1080_60_420.y4m", 404_352_840, 1920, 1080, 60, "9d173243d13610d2aa8a271571a4b4e7"),
    "DOTA2": ("games", SYN + "DOTA2_1920x1080_60_8bit_420.y4m", 404_352_840, 1920, 1080, 60, "689f67a7054ef125a56e5f8d5209702c"),
    "EuroTruckSimulator2": ("games", SYN + "EuroTruckSimulator2_1920x1080p60_v2.y4m", 404_352_821, 1920, 1080, 60, "db25b6588cf79bd8cc15d81834ca6bc3"),
    "MINECRAFT": ("games", SYN + "MINECRAFT_1080p_60_8bit.y4m", 404_352_840, 1920, 1080, 60, "a7299bdf79b8a679521044f70683ac86"),
    "STARCRAFT": ("games", SYN + "STARCRAFT_1080p60.y4m", 404_352_821, 1920, 1080, 60, "a2eb4cc3823575e6522e45f463a678ac"),
    "WITCHER3": ("games", SYN + "WITCHER3_1920x1080_60_8bit_420.y4m", 404_352_840, 1920, 1080, 60, "cb150ab509b93a9a44080c416e00c9d7"),
}
PARTS = ("CSGO", "Fallout4", "GTAV", "Hearthstone", "RUST")


# seven camera videos are stored as 4:2:2; this is their one conversion (amendment 1c, part 2), fixed before any run
TO_420 = "scale=flags=lanczos+accurate_rnd+full_chroma_int"


def to_420(raw: bytes, w: int, h: int) -> bytes:
    """8-bit planar 4:2:2 frames -> 8-bit planar 4:2:0. Luma stays as it is; colour is halved in height only."""
    if len(raw) % (2 * w * h):
        raise ValueError(f"{len(raw)} bytes are not whole 4:2:2 frames of {w}x{h}")
    out = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv422p", "-s", f"{w}x{h}", "-i", "-", "-vf", TO_420,
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], input=raw, capture_output=True, check=True).stdout
    if len(out) * 4 != len(raw) * 3:
        raise RuntimeError(f"the conversion gave {len(out)} bytes for {len(raw)}")
    return out


def frame_bytes(w: int, h: int) -> int:
    return len(b"FRAME\n") + w * h + 2 * (-(-w // 2) * -(-h // 2))


def jobs() -> list[dict]:
    """What to fetch: `start` is the first byte at the source, `head` what is written in front of it."""
    out = [{"name": n, "group": g, "url": SITE + u, "start": 0, "length": b, "whole": b, "head": b"", "w": w, "h": h, "fps": f, "md5": m}
           for n, (g, u, b, w, h, f, m) in WHOLE.items()]
    one = frame_bytes(1920, 1080)
    out += [{"name": n, "group": "games", "url": f"{SITE}{TWITCH}{n}.y4m", "start": len(LONG_HEAD) + FIRST * one, "length": FRAMES * one,
             "whole": LONG_BYTES, "head": LONG_HEAD, "w": 1920, "h": 1080, "fps": 60, "md5": None} for n in PARTS]
    return out


def path_of(job: dict) -> Path:
    return CLIPS / job["group"] / f"{job['name']}.y4m"


def fetch(job: dict) -> str:
    """Into <name>.part, going on where an earlier try stopped; renamed only when every byte is there."""
    path = path_of(job)
    total = len(job["head"]) + job["length"]
    if path.is_file() and path.stat().st_size == total:
        return f"{job['name']}: here already"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    if not part.is_file() or part.stat().st_size < len(job["head"]):
        part.write_bytes(job["head"])
    began, first = time.time(), part.stat().st_size
    with part.open("ab") as f:
        while (have := part.stat().st_size) < total:
            at = job["start"] + have - len(job["head"])
            end = job["start"] + job["length"] - 1
            request = urllib.request.Request(job["url"], headers=AGENT | {"Range": f"bytes={at}-{end}"})
            with urllib.request.urlopen(request, timeout=60) as r:
                if r.status != 206 or r.headers["Content-Range"] != f"bytes {at}-{end}/{job['whole']}":
                    raise OSError(f"{job['name']}: the server sent {r.status} {r.headers['Content-Range']}, the file there may have changed")
                while block := r.read(BLOCK):
                    f.write(block)
            f.flush()
    if part.stat().st_size != total:
        raise OSError(f"{job['name']}: {part.stat().st_size} bytes, expected {total}")
    os.replace(part, path)
    return f"{job['name']}: done, {(total - first) / 1e6:.0f} MB in {(time.time() - began) / 60:.1f} min"


def cmd_fetch() -> int:
    failed = []

    def one(job: dict) -> None:
        for wait in (5, 20, 60, 180, 0):
            try:
                done = fetch(job)
                print(time.strftime("[%m-%d %H:%M] "), done, flush=True)
                return
            except OSError as e:                 # a dropped connection: go on from the bytes that are here
                print(time.strftime("[%m-%d %H:%M] "), f"{job['name']}: {e!r}", flush=True)
                time.sleep(wait)
        failed.append(job["name"])

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, jobs()))
    print("not complete: " + ", ".join(failed) if failed else "ALL CLIPS ARE HERE", flush=True)
    return 1 if failed else 0


def check(job: dict, path: Path) -> dict:
    """The file is what the list says. Reads it once, frame by frame."""
    md5, sha, problems = hashlib.md5(), hashlib.sha256(), []
    size = frame_bytes(job["w"], job["h"])
    with path.open("rb") as f:
        head = f.readline(200)
        md5.update(head), sha.update(head)
        words = head.decode("ascii", "replace").split()
        for want in ("YUV4MPEG2", f"W{job['w']}", f"H{job['h']}", f"F{job['fps']}:1"):
            if want not in words:
                problems.append(f"no {want} in the header")
        if not any(w in ("C420jpeg", "C420mpeg2", "C420") for w in words):
            problems.append("not 8-bit 4:2:0")
        frames = 0
        while data := f.read(size):
            md5.update(data), sha.update(data)
            if len(data) != size or not data.startswith(b"FRAME\n"):
                problems.append(f"frame {frames} is broken")
                break
            frames += 1
    if frames != FRAMES:
        problems.append(f"{frames} frames instead of {FRAMES}")
    if job["md5"] and md5.hexdigest() != job["md5"]:
        problems.append("the MD5 is not the published one")
    return {"group": job["group"], "file": path.name, "source": job["url"], "first_byte": job["start"], "bytes": path.stat().st_size, "width": job["w"],
            "height": job["h"], "fps": job["fps"], "frames": frames, "sha256": sha.hexdigest(), "published_md5": bool(job["md5"]), "problems": problems}


def cmd_check() -> int:
    if missing := [j["name"] for j in jobs() if not path_of(j).is_file()]:
        print("not here yet:", ", ".join(missing))
        return 1
    with ThreadPoolExecutor(4) as pool:
        clips = dict(zip((j["name"] for j in jobs()), pool.map(lambda j: check(j, path_of(j)), jobs())))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clips.json").write_text(json.dumps({"plan": "docs/PLAN_hybrid.md, amendment 1c part 1", "folder": CLIPS.as_posix(), "clips": clips}, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, c in clips.items():
        print(f"{name:26} {c['group']:6} {c['width']}x{c['height']} {c['fps']} fps {c['frames']} frames  "
              f"{'MD5 as published' if c['published_md5'] else 'no MD5 published'}  {'; '.join(c['problems']) or 'ok'}")
    bad = [n for n, c in clips.items() if c["problems"]]
    print("PROBLEMS: " + ", ".join(bad) if bad else f"ALL {len(clips)} CLIPS ARE AS LISTED")
    return 1 if bad else 0


def luma(path: Path, w: int, h: int, i: int, head: int = 0, marker: int = 0):
    import numpy as np
    from PIL import Image

    size = marker + w * h + 2 * (-(-w // 2) * -(-h // 2))
    return Image.fromarray(np.fromfile(path, np.uint8, w * h, offset=head + i * size + marker).reshape(h, w))


def small(image):
    import numpy as np

    return np.asarray(image.convert("L").resize((160, 90)), dtype=np.float64).ravel()


def correlation(a, b) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float((a @ a * (b @ b)) ** 0.5)
    return float(a @ b) / d if d else 0.0


def cmd_overlap(listed: str = "clips.json", result_file: str = "overlap.json") -> int:
    import re

    import numpy as np
    from PIL import Image

    sys.path.insert(0, str(ROOT / "outputs" / "p12_audit2"))
    from c1_leakage import phash

    info = json.loads((OUT / listed).read_text(encoding="utf-8"))["clips"]
    test = []                                                   # (clip, frame, how to read it)
    for name, c in info.items():
        path = CLIPS / c["group"] / c["file"]
        head = len(path.open("rb").readline(200))
        test += [(name, i, (path, c["width"], c["height"], i, head, 6)) for i in range(c["frames"])]
    here = [("davis", p.relative_to(ROOT).as_posix(), p) for p in sorted((ROOT / "data/external/DAVIS/JPEGImages/480p").glob("*/*.jpg"))]
    for kind in ("train", "dev"):
        for p in sorted(Path(f"C:/hybrid_scratch/screen/{kind}").glob("*.yuv")):
            w, h, _, n = map(int, re.search(r"_(\d+)x(\d+)_(\d+)fps_(\d+)f", p.name).groups())
            here += [(f"screen {kind}", f"{p.name} frame {i}", (p, w, h, i)) for i in range(n)]

    def read(source):
        return luma(*source) if isinstance(source, tuple) else Image.open(source)

    with ThreadPoolExecutor(8) as pool:
        t = np.array(list(pool.map(lambda x: phash(read(x[2])), test)), dtype=np.uint64)
        k = np.array(list(pool.map(lambda x: phash(read(x[2])), here)), dtype=np.uint64)
    vimeo = [np.load(ROOT / f"outputs/p12_audit2/c1_vimeo_hashes_chunk{c}.npy") for c in range(1, 11)]
    names = np.array([x[0] for x in test])
    result = {n: {"nearest_bits": 64, "candidates_here": 0, "matches": [], "candidates_vimeo": 0, "vimeo_frames_of_clip": 0, "vimeo_nearest": 64} for n in info}
    for start in range(0, len(k), 4096):
        d = np.bitwise_count(k[start:start + 4096, None] ^ t[None, :])
        for n in info:
            result[n]["nearest_bits"] = min(result[n]["nearest_bits"], int(d[:, names == n].min()))
        for i, j in zip(*np.nonzero(d <= THRESHOLD)):
            r, other = result[test[j][0]], here[start + i]
            r["candidates_here"] += 1
            if len(r["matches"]) < 20 and (c := correlation(small(read(test[j][2])), small(read(other[2])))) >= CORRELATION:
                r["matches"].append({"frame": int(test[j][1]), "same_as": other[1], "bits": int(d[i, j]), "correlation": round(c, 4)})
    hit = np.zeros(len(t), dtype=bool)
    for v in vimeo:
        for start in range(0, len(v), 8192):
            d = np.bitwise_count(v[start:start + 8192, None] ^ t[None, :])
            best, close = d.min(0), (d <= THRESHOLD).sum(0)
            hit |= best <= THRESHOLD
            for n in info:
                result[n]["vimeo_nearest"] = min(result[n]["vimeo_nearest"], int(best[names == n].min()))
                result[n]["candidates_vimeo"] += int(close[names == n].sum())
    for n in info:
        result[n]["vimeo_frames_of_clip"] = int(hit[names == n].sum())
    drop = [n for n, r in result.items() if r["matches"]]
    ask = [n for n, r in result.items() if r["candidates_vimeo"] and n not in drop]
    (OUT / result_file).write_text(json.dumps({"rule": "docstring of scripts/fetch_final_clips.py", "test_frames": len(t), "frames_here": len(k), "vimeo_frames": sum(map(len, vimeo)),
                                                  "drop": drop, "for_the_user": ask, "clips": result}, indent=1) + "\n", encoding="utf-8", newline="\n")
    for n, r in result.items():
        print(f"{n:26} on this laptop: nearest {r['nearest_bits']:2} bits, {r['candidates_here']} candidates, {len(r['matches'])} matches   "
              f"Vimeo: nearest {r['vimeo_nearest']:2} bits, {r['candidates_vimeo']} candidates on {r['vimeo_frames_of_clip']} of its frames")
    print(f"{len(t)} frames against {len(k)} here and {sum(map(len, vimeo))} Vimeo hashes")
    print("DROP: " + ", ".join(drop) if drop else "NO CLIP HAS A MATCH", "| FOR THE USER: " + ", ".join(ask) if ask else "| nothing for the user to decide")
    return 0


if __name__ == "__main__":
    raise SystemExit({"fetch": cmd_fetch, "check": cmd_check, "overlap": cmd_overlap}[sys.argv[1]]())
