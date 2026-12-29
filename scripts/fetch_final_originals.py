"""Download and check the original camera and animation files of the final test (docs/PLAN_hybrid.md,
amendment 1c part 2). The list, the frames and the one colour conversion are fixed there.

    python scripts/fetch_final_originals.py fetch      # finished clips are kept; run again to go on
    python scripts/fetch_final_originals.py check      # size, header, frame count, SHA-256
    python scripts/fetch_final_originals.py overlap    # are any frames also in the training data?

Every clip becomes one 8-bit 4:2:0 y4m file with its real frame rate: the first 96 frames (300 for
Bosphorus and Jockey, the two long clips), and for the four films the 96 frames after the first 240. Only
the seven 4:2:2 videos are converted (`to_420`); all other samples are copied as they are. As with the
screen and game clips, only programs read the files: nothing is shown, encoded or scored before the one
final run. The UVG archives stay in _archives.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import lzma
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fetch_final_clips as fc  # noqa: E402

W, H, FRAMES = 1920, 1080, 96
RAW_420, RAW_422, MARK = W * H * 3 // 2, W * H * 2, b"FRAME\n"
Y4M = "https://media.xiph.org/video/derf/y4m/"
UVG = "https://ultravideo.fi/video/{}_1920x1080_120fps_420_8bit_YUV_RAW.7z"
UVG_FRAMES = {"Beauty": 96, "Bosphorus": 300, "HoneyBee": 96, "Jockey": 300, "ReadySetGo": 96, "ShakeNDry": 96, "YachtRide": 96}
P25, P30, NTSC = "25:1", "30:1", "30000:1001"
XIPH = {                                         # name: (file, frame rate, stored as 4:2:2)
    **{n: (f"{n}_1080p25.y4m", P25, False) for n in ("blue_sky", "pedestrian_area", "riverbed", "rush_hour", "station2", "sunflower", "tractor")},
    **{n: (f"{n}_1080p30.y4m", P30, False) for n in ("dinner", "factory", "life")},
    **{n: (f"{n}_1080p.y4m", NTSC, True) for n in ("aspen", "controlled_burn", "red_kayak", "snow_mnt", "speed_bag", "touchdown_pass", "west_wind_easy")},
}
FILMS = {"big_buck_bunny": ("big_buck_bunny_1080p24.y4m.xz", "24:1"), "elephants_dream": ("elephants_dream_1080p24.y4m.xz", "24:1"),
         "sintel_trailer": ("sintel_trailer_2k_1080p24.y4m", "24:1"), "sita_sings_the_blues": ("sita_sings_the_blues_1080p24.y4m.xz", "24000:1001")}
SKIP = 240                                       # a film's first 10 s are titles
MCL_COUNT = 30


def path_of(group: str, name: str) -> Path:
    return fc.CLIPS / group / f"{name}.y4m"


def frames_of(group: str, name: str) -> int:
    return UVG_FRAMES[name] if group == "uvg" else FRAMES


def header(rate: str) -> bytes:
    return f"YUV4MPEG2 W{W} H{H} F{rate} Ip A1:1 C420jpeg\n".encode()


def stream(url: str, start: int = 0, block: int = 1 << 20) -> Iterator[bytes]:
    """The bytes of a file from `start` on; a dropped connection goes on where it stopped."""
    at, whole, tries = start, None, 0
    while whole is None or at < whole:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=fc.AGENT | {"Range": f"bytes={at}-"}), timeout=60) as r:
                size = int(r.headers["Content-Range"].split("/")[1]) if r.status == 206 else -1
                if size < 0 or not r.headers["Content-Range"].startswith(f"bytes {at}-") or whole not in (None, size):
                    raise RuntimeError(f"{url}: the server sent {r.status} {r.headers['Content-Range']}")
                whole = size
                while data := r.read(block):
                    at += len(data)
                    tries = 0
                    yield data
            if at < whole:
                raise OSError("the connection ended early")
        except (OSError, http.client.HTTPException) as e:
            tries += 1
            if tries > 6:
                raise
            print(f"    {url.rsplit('/', 1)[1]}: {e!r}, going on at {at}", flush=True)
            time.sleep(5 * tries)


def unpack(blocks: Iterator[bytes]) -> Iterator[bytes]:
    d = lzma.LZMADecompressor()
    for data in blocks:
        while data:
            out = d.decompress(data)
            data = b""
            if d.eof:                            # an .xz file may hold several streams
                data, d = d.unused_data, lzma.LZMADecompressor()
            if out:
                yield out


def y4m_frames(blocks: Iterator[bytes], rate: str, raw: int, colour: tuple[str, ...], skip: int, count: int) -> Iterator[bytes]:
    """`count` frames after the first `skip`, without their markers."""
    have = bytearray()
    for data in blocks:
        have += data
        if b"\n" in have:
            break
    end = have.index(b"\n")
    words = have[:end].decode("ascii", "replace").split()
    if not {"YUV4MPEG2", f"W{W}", f"H{H}", f"F{rate}", "Ip"} <= set(words) or [w for w in words if w[0] == "C"] not in [[c] if c else [] for c in colour]:
        raise ValueError(f"unexpected header: {' '.join(words)}")
    del have[:end + 1]
    size = len(MARK) + raw
    for i in range(skip + count):
        while len(have) < size:
            have += next(blocks)
        if not have.startswith(MARK):
            raise ValueError(f"frame {i} has no marker")
        if i >= skip:
            yield bytes(have[len(MARK):size])
        del have[:size]


def raw_frames(file, count: int) -> Iterator[bytes]:
    for i in range(count):
        parts, left = [], RAW_420
        while left and (data := file.read(left)):
            parts.append(data)
            left -= len(data)
        if left:
            raise ValueError(f"the source ends in frame {i}")
        yield b"".join(parts)


def write(group: str, name: str, rate: str, frames: Iterator[bytes]) -> None:
    path = path_of(group, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    part, n = path.with_suffix(".part"), 0
    with part.open("wb") as f:
        f.write(header(rate))
        for frame in frames:
            if len(frame) != RAW_420:
                raise ValueError(f"{name}: a frame has {len(frame)} bytes")
            f.write(MARK + frame)
            n += 1
    if n != frames_of(group, name):
        raise ValueError(f"{name}: {n} frames")
    os.replace(part, path)


def get_xiph(name: str) -> dict:
    file, rate, is_422 = XIPH[name]
    frames = y4m_frames(stream(Y4M + file), rate, RAW_422 if is_422 else RAW_420, ("C422",) if is_422 else ("", "C420jpeg"), 0, FRAMES)
    write("xiph", name, rate, (fc.to_420(f, W, H) for f in frames) if is_422 else frames)
    return {"source": Y4M + file, "rate": rate, "first_frame": 0, "converted_from_422": is_422}


def get_film(name: str) -> dict:
    file, rate = FILMS[name]
    blocks = stream(Y4M + file)
    write("films", name, rate, y4m_frames(unpack(blocks) if file.endswith(".xz") else blocks, rate, RAW_420, ("C420jpeg",), SKIP, FRAMES))
    return {"source": Y4M + file, "rate": rate, "first_frame": SKIP, "converted_from_422": False}


def get_uvg(name: str) -> dict:
    import py7zr

    url, folder = UVG.format(name), fc.CLIPS / "_archives"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / url.rsplit("/", 1)[1]
    if not archive.is_file():
        part = archive.with_suffix(".part")
        with part.open("ab") as f:
            for data in stream(url, f.tell()) if whole_size(url) > f.tell() else ():
                f.write(data)
        os.replace(part, archive)
    work = fc.CLIPS / "_work" / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    with py7zr.SevenZipFile(archive) as z:
        inside = [n for n in z.getnames() if n.lower().endswith(".yuv")]
        if len(inside) != 1:
            raise ValueError(f"{archive.name} holds {z.getnames()}")
        z.extract(path=work, targets=inside)
    with (work / inside[0]).open("rb") as f:
        write("uvg", name, "120:1", raw_frames(f, UVG_FRAMES[name]))
    shutil.rmtree(work)
    return {"source": url, "rate": "120:1", "first_frame": 0, "converted_from_422": False, "archive_bytes": archive.stat().st_size}


def whole_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, headers=fc.AGENT | {"Range": "bytes=0-0"}), timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def mcl_sources() -> dict[str, tuple[int, str, int]]:
    """name: (number of the zip, member, frame rate)"""
    import prepare_mcljcv as pm

    out = {}
    with ThreadPoolExecutor(4) as pool:
        for i, names in zip(pm.ZIPS, pool.map(lambda i: zipfile.ZipFile(pm.RemoteFile(pm.REPO + pm.ZIP_NAME.format(i))).namelist(), pm.ZIPS)):
            out |= {m.group(1): (i, n, int(m.group(2))) for n in names if (m := pm.MEMBER.search(n))}
    if len(out) != MCL_COUNT:
        raise ValueError(f"{len(out)} MCL-JCV sources, expected {MCL_COUNT}")
    return dict(sorted(out.items()))


def get_mcl(name: str, source: tuple[int, str, int]) -> dict:
    import prepare_mcljcv as pm

    number, member, fps = source
    url = pm.REPO + pm.ZIP_NAME.format(number)
    with zipfile.ZipFile(pm.RemoteFile(url)).open(member) as f:
        write("mcljcv", name, f"{fps}:1", raw_frames(f, FRAMES))
    return {"source": f"{url} : {member}", "rate": f"{fps}:1", "first_frame": 0, "converted_from_422": False}


def cmd_fetch() -> int:
    store = fc.OUT / "originals_sources.json"
    fc.OUT.mkdir(parents=True, exist_ok=True)
    known = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else {}
    failed = []

    def one(group: str, name: str, get) -> None:
        key = f"{group}/{name}"
        if key in known and path_of(group, name).is_file():
            return
        for wait in (10, 60, 0):
            began = time.time()
            try:
                info = get()
                known[key] = info
                store.write_text(json.dumps(dict(sorted(known.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
                print(time.strftime("[%m-%d %H:%M]"), f"{key}: done in {(time.time() - began) / 60:.1f} min  ({len(known)} of {total})", flush=True)
                return
            except Exception as e:               # noqa: BLE001  one clip must not stop the others
                print(time.strftime("[%m-%d %H:%M]"), f"{key}: {e!r}", flush=True)
                time.sleep(wait)
        failed.append(key)

    total = len(UVG_FRAMES) + MCL_COUNT + len(XIPH) + len(FILMS)
    with ThreadPoolExecutor(4) as xiph, ThreadPoolExecutor(1) as uvg, ThreadPoolExecutor(3) as mcl:
        for n in FILMS:
            xiph.submit(one, "films", n, lambda n=n: get_film(n))
        for n in XIPH:
            xiph.submit(one, "xiph", n, lambda n=n: get_xiph(n))
        for n in UVG_FRAMES:
            uvg.submit(one, "uvg", n, lambda n=n: get_uvg(n))
        try:
            for n, s in mcl_sources().items():
                mcl.submit(one, "mcljcv", n, lambda n=n, s=s: get_mcl(n, s))
        except Exception as e:                   # noqa: BLE001
            print(f"MCL-JCV: {e!r}", flush=True)
            failed.append("mcljcv")
    done = len(known) == total and not failed
    print("ALL ORIGINALS ARE HERE" if done else f"not complete: {', '.join(failed)}", flush=True)
    return 0 if done else 1


def check(group: str, name: str, info: dict) -> dict:
    path, sha, problems, n = path_of(group, name), hashlib.sha256(), [], 0
    with path.open("rb") as f:
        head = f.readline(200)
        sha.update(head)
        if head != header(info["rate"]):
            problems.append("wrong header")
        while data := f.read(len(MARK) + RAW_420):
            sha.update(data)
            if len(data) != len(MARK) + RAW_420 or not data.startswith(MARK):
                problems.append(f"frame {n} is broken")
                break
            n += 1
    if n != frames_of(group, name):
        problems.append(f"{n} frames instead of {frames_of(group, name)}")
    return {"group": group, "file": path.name, **info, "bytes": path.stat().st_size, "width": W, "height": H, "frames": n, "sha256": sha.hexdigest(), "problems": problems}


def cmd_check() -> int:
    known = json.loads((fc.OUT / "originals_sources.json").read_text(encoding="utf-8"))
    total = len(UVG_FRAMES) + MCL_COUNT + len(XIPH) + len(FILMS)
    with ThreadPoolExecutor(4) as pool:
        clips = dict(zip(known, pool.map(lambda k: check(*k.split("/"), known[k]), known)))
    (fc.OUT / "originals.json").write_text(json.dumps({"plan": "docs/PLAN_hybrid.md, amendment 1c part 2", "folder": fc.CLIPS.as_posix(), "conversion_of_422": fc.TO_420,
                                                       "clips": clips}, indent=1) + "\n", encoding="utf-8", newline="\n")
    for k, c in clips.items():
        print(f"{k:30} {c['rate']:>10} {c['frames']:3} frames  {'from 4:2:2  ' if c['converted_from_422'] else ''}{'; '.join(c['problems']) or 'ok'}")
    bad = [k for k, c in clips.items() if c["problems"]]
    same = len(clips) - len({c["sha256"] for c in clips.values()})
    ok = not bad and not same and len(clips) == total
    print(f"ALL {total} CLIPS ARE AS LISTED" if ok else f"PROBLEMS: {bad}, {same} doubles, {len(clips)} of {total} clips")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit({"fetch": cmd_fetch, "check": cmd_check, "overlap": lambda: fc.cmd_overlap("originals.json", "originals_overlap.json")}[sys.argv[1]]())
