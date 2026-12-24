"""MP4 files for the web player (docs/PLAN_hybrid.md, "MP4 files"): makes the test files and checks the
player's reader against ffprobe.

    python scripts/hybrid_mp4.py make FOLDER          # the test files, from ffmpeg (and Windows, Chrome: see PLAN)
    python scripts/hybrid_mp4.py agree FOLDER [OUT.json]   # pass mark 1: every picture and sound frame
    python scripts/hybrid_mp4.py pages                # the files for the player, in serve.py's scratch folder
    python scripts/hybrid_mp4.py player rtx|intel     # pass marks 2, 3, 4 and 6 in Chrome on that chip (4 min)
    python scripts/hybrid_mp4.py nothing OUT.json     # pass mark 5, in Chrome
    python scripts/hybrid_mp4.py judge OUT.json       # what the pages reported
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from nvc.hybrid import sei  # noqa: E402

FFMPEG = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
ROOT = Path(__file__).parent.parent
MESSAGE_LEVELS = [4, 4, 9, 9, 9, 9, 15, 2]


def run(*cmd, **kw) -> bytes:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))[:300]}\n{r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout


def sent(out: Path, rate: str = "30", frames: int = 90, size: str = "320x180") -> Path:
    """A short H.264 stream with the sender's side messages (true CRCs) in it; no B-frames, as the sender."""
    es = run(*FFMPEG, "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}", "-frames:v", frames, "-pix_fmt", "yuv420p",
             "-c:v", "libx264", "-preset", "veryfast", "-g", "15", "-bf", "0", "-crf", "24", "-f", "h264", "-")
    w, h = map(int, size.split("x"))
    yuv = run(*FFMPEG, "-f", "h264", "-i", "-", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-", input=es)
    split, sched, aus, n = sei.AccessUnitSplitter(), sei.SideSchedule(), [], w * h * 3 // 2
    for i, au in enumerate(split.feed(es) + split.flush()):
        level = MESSAGE_LEVELS[i // 3 % 8]
        if sched.due(sei.is_idr(au), level):
            f = yuv[i * n:(i + 1) * n]
            au = sei.insert(au, sei.sei_nal(9, level, sei.frame_crc(f[:w * h], f[w * h:w * h * 5 // 4], f[w * h * 5 // 4:])))
        aus.append(au)
    if len(aus) != frames:
        raise RuntimeError(f"{len(aus)} pictures, not {frames}")
    out.write_bytes(b"".join(aus))
    return out


# --- editing a finished file, for what ffmpeg does not write -----------------------------------------------------------

def boxes(b: bytes, start: int = 0, end: int | None = None):
    end = len(b) if end is None else end
    while start + 8 <= end:
        size, kind, head = struct.unpack(">I", b[start:start + 4])[0], b[start + 4:start + 8], 8
        if size == 1:
            size, head = struct.unpack(">Q", b[start + 8:start + 16])[0], 16
        size = size or end - start
        yield kind, start, start + head, start + size
        start += size


def rewrite(b: bytes, path: list[bytes], change) -> bytes:
    """`b` (a list of boxes) with the content of every box at `path` replaced by change(content); None: left out."""
    out = []
    for kind, at, start, end in boxes(b):
        if kind != path[0]:
            out.append(b[at:end])
            continue
        content = b[start:end]
        new = change(kind, content) if len(path) == 1 else (kind, rewrite(content, path[1:], change))
        if new is not None:
            out.append(struct.pack(">I", 8 + len(new[1])) + new[0] + new[1])
    return b"".join(out)


STBL = [b"moov", b"trak", b"mdia", b"minf", b"stbl"]


def handler_is(video: bool, content: bytes) -> bool:
    return (b"vide" in content[:4000]) == video


def wide_positions(b: bytes) -> bytes:
    def change(kind, c):
        n = struct.unpack(">I", c[4:8])[0]
        return b"co64", c[:8] + b"".join(struct.pack(">Q", x) for x in struct.unpack(f">{n}I", c[8:8 + 4 * n]))
    out = rewrite(b, [*STBL, b"stco"], change)                # the index is at the end: no position changes
    kind, at, start, end = next(x for x in boxes(out) if x[0] == b"free")     # ffmpeg leaves 8 bytes for a long mdat header
    size = struct.unpack(">I", out[end:end + 4])[0]
    assert out[end + 4:end + 8] == b"mdat" and end - at == 8
    return out[:at] + struct.pack(">I4sQ", 1, b"mdat", size + 8) + out[end + 8:]


def cut_middle(b: bytes, seconds: float, gap: float) -> bytes:
    """Leaves out `gap` seconds from `seconds` on, in every track, by its edit list only."""
    i = b.index(b"mvhd") + 4
    movie = struct.unpack(">I", b[i + 12:i + 16])[0]

    def trak(kind, c):
        scale = struct.unpack(">I", next(c[s + 12:s + 16] for k, _, s, _ in boxes(c, *next((s, e) for k, _, s, e in boxes(c) if k == b"mdia")) if k == b"mdhd"))[0]

        def elst(_, e):
            n, first = struct.unpack(">II", e[4:12])
            length, media, rate = struct.unpack(">IiI", e[8:20])
            assert n == 1
            a = round(seconds * movie)
            rest = length - a - round(gap * movie)
            return b"elst", e[:4] + struct.pack(">IIiIIiI", 2, a, media, rate, rest, media + round((seconds + gap) * scale), rate)
        return kind, rewrite(c, [b"edts", b"elst"], elst)
    return rewrite(b, [b"moov", b"trak"], trak)


def sets_only_in_pictures(b: bytes) -> bytes:
    def stsd(kind, c):
        i = c.index(b"avcC") - 4
        size = struct.unpack(">I", c[i:i + 4])[0]
        small = struct.pack(">I", 15) + b"avcC" + c[i + 8:i + 13] + b"\xe0\x00"
        entry = struct.unpack(">I", c[8:12])[0]
        return kind, c[:8] + struct.pack(">I", entry - size + 15) + b"avc3" + c[16:i] + small + c[i + size:]
    return rewrite(b, [*STBL, b"stsd"], lambda k, c: stsd(k, c) if b"avcC" in c else (k, c))


def make(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    beeps = ["-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*1000*t)*lt(mod(t,1),0.05)':s=48000:d=4"]
    aac = ["-c:a", "aac", "-b:a", "96k"]
    raw, rates = folder / "sent.264", {"24000/1001": "sent_24000.264", "25": "sent_25.264", "60": "sent_60.264"}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda x: sent(*x), [(raw, "30"), *((folder / f, r) for r, f in rates.items())]))
    b_frames = ["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3"]     # raw H.264 with B-frames has no times
    encode = ["-map", "0:v", "-map", "1:a", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-g", "15", "-bf", "3", *aac, "-shortest"]
    copy = ["-c:v", "copy"]

    def h264(path: Path, rate: str = "30") -> list:     # raw H.264 with even times, by way of MPEG-TS (as `hybrid_live.py mux`)
        ts = path.with_suffix(".ts")
        if not ts.exists():
            run(*FFMPEG, "-fflags", "+genpts", "-r", rate, "-f", "h264", "-i", path, "-c:v", "copy", "-f", "mpegts", ts)
        return ["-i", ts]

    both = ["-map", "0:v", "-map", "1:a", *copy, *aac, "-shortest"]
    jobs = {
        "end": [*h264(raw), *beeps, *both],
        "front": [*h264(raw), *beeps, *both, "-movflags", "+faststart"],
        "frag_key": [*h264(raw), *beeps, *both, "-movflags", "+frag_keyframe+empty_moov"],
        "frag_moof": [*h264(raw), *beeps, *both, "-movflags", "+frag_keyframe+delay_moov+default_base_moof+separate_moof"],
        "frag_short": [*h264(raw), *beeps, *both, "-movflags", "+empty_moov+omit_tfhd_offset", "-frag_duration", "200000"],
        "b_frames": [*b_frames, *beeps, *encode],
        "b_frames_frag": [*b_frames, *beeps, *encode, "-movflags", "+frag_keyframe+delay_moov+negative_cts_offsets"],
        "rate_23976": [*h264(folder / "sent_24000.264", "24000/1001"), *beeps, *both],
        "rate_25": [*h264(folder / "sent_25.264", "25"), *beeps, *both],
        "rate_60": [*h264(folder / "sent_60.264", "60"), *beeps, *both],
        "uneven": [*h264(raw), "-map", "0:v", *copy, "-bsf:v", "setts=ts='N*3000+if(gt(N,20),1500)+if(gt(N,40),1080000)+if(gt(N,60),45000*(N-60))'"],
        "uneven_frag": [*h264(raw), "-map", "0:v", *copy, "-bsf:v", "setts=ts='N*3000+if(gt(N,20),1500)+if(gt(N,40),1080000)+if(gt(N,60),45000*(N-60))'",
                        "-movflags", "+frag_keyframe+empty_moov"],
        "silent": [*h264(raw), "-map", "0:v", *copy, "-movflags", "+faststart"],
        "video_later": ["-itsoffset", "0.7", *h264(raw), *beeps, *both],
        "sound_later": [*h264(raw), "-itsoffset", "0.7", *beeps, *both],
        "sets_in_index": [*h264(raw), *beeps, *both, "-bsf:v", "filter_units=remove_types=7|8|9"],
        "quicktime.mov": [*h264(raw), *beeps, *both],
        "sound_44100": [*h264(raw), *beeps, *both, "-ar", "44100", "-ac", "2"],
    }

    def one(item):
        name, args = item
        run(*FFMPEG, *args, folder / (name if "." in name else f"{name}.mp4"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, jobs.items()))
    end = (folder / "end.mp4").read_bytes()
    (folder / "wide.mp4").write_bytes(wide_positions(end))
    (folder / "middle_out.mp4").write_bytes(cut_middle(end, *CUT["middle_out"][1:]))
    (folder / "words.srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nhello\n", encoding="utf-8")
    more = {
        "tmp.mp4": [*h264(raw), *beeps, *both, "-bsf:v", "dump_extra"],
        "cut_start": ["-ss", "1.3", "-i", folder / "end.mp4", "-c", "copy"],
        "cut_both_b": ["-ss", "1.3", "-i", folder / "b_frames.mp4", "-t", "1", "-c", "copy"],
        "more_tracks": ["-f", "lavfi", "-i", "color=red:size=64x64", "-i", folder / "words.srt", *beeps, "-f", "lavfi", "-i", "sine=frequency=300:duration=3", *h264(raw),
                        "-map", "0:v", "-map", "3:a", "-map", "2:a", "-map", "1:s", "-map", "4:v", "-frames:v:0", "1", "-c:v:0", "mjpeg", "-c:v:1", "copy", *aac, "-c:s", "mov_text",
                        "-disposition:v:0", "attached_pic", "-disposition:a:0", "0", "-disposition:a:1", "default", "-timecode", "01:00:00:00"],
    }
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, more.items()))
    (folder / "sets_in_pictures.mp4").write_bytes(sets_only_in_pictures((folder / "tmp.mp4").read_bytes()))
    for f in ("tmp.mp4", "words.srt"):
        (folder / f).unlink()
    return files(folder)


def files(folder: Path) -> list[Path]:
    return sorted([*folder.glob("*.mp4"), *folder.glob("*.mov")])


def unplayable(out: Path, whole: Path) -> dict[str, tuple[Path, str]]:
    """Files with nothing to play: name -> (file, what the message must contain)."""
    b = whole.read_bytes()
    index = next(at for k, at, *_ in boxes(b) if k == b"moov")
    lavfi = ["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=1"]
    run(*FFMPEG, "-i", whole, "-map", "0:a", "-c", "copy", "-f", "mp4", out / "no_video.mp4")
    run(*FFMPEG, *lavfi, "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", "log-level=none", "-tag:v", "hvc1", out / "no_h265.mp4")

    def no_samples(_, c):
        return b"stsz", c[:4] + b"\0" * 8

    def encrypted(_, c):
        return b"stsd", c.replace(b"avc1", b"encv")
    data = {
        "no_index": (b[:index], "its index is missing"),
        "no_pictures": (rewrite(b, [*STBL, b"stsz"], no_samples), "no playable H.264 video"),
        "no_password": (rewrite(b, [*STBL, b"stsd"], encrypted), "encrypted"),
        "no_sense": (b[:32] + hashlib.sha512(b).digest() * 4000, "its index is missing"),
        "no_whole_index": (b[:index + 200], "its index is cut off"),
    }
    cases = {"no_video": (out / "no_video.mp4", "no video in this file, only sound"), "no_h265": (out / "no_h265.mp4", "H.265")}
    for name, (content, says) in data.items():
        (out / f"{name}.mp4").write_bytes(content)
        cases[name] = (out / f"{name}.mp4", says)
    return cases


# --- the comparison ---------------------------------------------------------------------------------------------------

def probe(f: Path) -> dict:
    return json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_packets", "-show_data_hash", "md5", "-of", "json", f))


def as_annexb(sample: bytes, sets: list[bytes]) -> bytes:
    nals, i = [], 0
    while i < len(sample):
        n = struct.unpack(">I", sample[i:i + 4])[0]
        nals.append(sample[i + 4:i + 4 + n])
        i += 4 + n
    assert i == len(sample)
    nals = [n for n in nals if n]
    kinds = {n[0] & 31 for n in nals}
    if 5 in kinds and not {7, 8} <= kinds:
        k = 1 if nals[0][0] & 31 == 9 else 0
        nals[k:k] = sets
    return b"".join(b"\0\0\0\1" + n for n in nals)


# Where ffprobe is not taken at its word:
#   - b_frames_frag: it adds a constant 1024/15360 s to the pictures of a fragmented file with negative
#     composition offsets, not to the sound; the index says 0 for the first picture (ISO 14496-12: decode
#     time + offset), as it does for b_frames.mp4, which has the same pictures: those times are used;
#   - middle_out: it lists some packets twice and puts the sound behind the cut up to one frame later than
#     the edit list says. The cut was made here, so the truth is known: end.mp4 without that piece;
#   - in fragmented files it does not mark sound that lies wholly before the start as not heard.
TIMES_OF = {"b_frames_frag": "b_frames"}
CUT = {"middle_out": ("end", 1.2, 0.7)}


def packets_of(f: Path) -> tuple[list, list]:
    """What must be read: pictures [(ticks, shown, key, bytes)] and sound frames [(ticks, heard, bytes)]."""
    p, data = probe(f), f.read_bytes()
    video = [s for s in p["streams"] if s.get("codec_name") == "h264"][0]
    sounds = [s for s in p["streams"] if s.get("codec_name") == "aac"]
    sound = next((s for s in sounds if s["disposition"]["default"]), sounds[0] if sounds else None)
    out = []
    for s in (video, sound):
        length = 1024 * 90000 / int(s["sample_rate"]) if s is sound and s else 0
        rows = []
        for x in p["packets"]:
            if s and x["stream_index"] == s["index"]:
                raw = data[int(x["pos"]):int(x["pos"]) + int(x["size"])]
                assert x["data_hash"] == "MD5:" + hashlib.md5(raw).hexdigest()
                t = Fraction(x["pts"]) * Fraction(s["time_base"]) * 90000
                rows.append([t, "D" not in x["flags"] and not (length and t + length <= 1), "K" in x["flags"], raw])
        out.append(rows)
    return out[0], out[1]


def expected(f: Path) -> tuple[list, list]:
    if f.stem in CUT:
        name, start, gap = CUT[f.stem]
        both = packets_of(f.with_stem(name))
        for rows in both:
            for x in rows:
                x[1] &= not start * 90000 <= x[0] < (start + gap) * 90000 - 0.5
                x[0] -= gap * 90000 if x[0] >= (start + gap) * 90000 - 0.5 else 0
        return both
    v, s = packets_of(f)
    if f.stem in TIMES_OF:
        for x, y in zip(v, packets_of(f.with_stem(TIMES_OF[f.stem]))[0], strict=True):
            x[0] = y[0]
    return v, s


def compare(f: Path, mine: dict, side: list | None) -> list[str]:
    """What differs between ffprobe's packets and the player's reader (nothing: they agree)."""
    if mine.get("error"):
        return [mine["error"]]
    data, bad = f.read_bytes(), []
    v, s = expected(f)
    i = data.index(b"avcC") + 4
    n = struct.unpack(">H", data[i + 6:i + 8])[0]
    j = i + 8 + n + 1
    sets = [data[i + 8:i + 8 + n], data[j + 2:j + 2 + struct.unpack(">H", data[j:j + 2])[0]]]
    if (len(v), len(s)) != (len(mine["all"]), len(mine["sound"])):
        bad.append(f"{len(mine['all'])} pictures and {len(mine['sound'])} sound frames, ffprobe {len(v)} and {len(s)}")
    for k, ((t, shown, marked, raw), (pts, key, hidden, md5)) in enumerate(zip(v, mine["all"])):
        unit = as_annexb(raw, sets)
        if hashlib.md5(unit).hexdigest() != md5:
            bad.append(f"picture {k}: other bytes")
        if hidden == shown:
            bad.append(f"picture {k}: hidden {hidden}, expected shown {shown}")
        if shown and abs(t - pts) > 1:
            bad.append(f"picture {k}: at {pts}, expected {float(t):.1f}")
        if key != any(x[0] & 31 == 5 for x in unit.split(b"\0\0\0\1")[1:]) or (key and not marked):
            bad.append(f"picture {k}: key {key}, marked {marked}")
    if mine["units"] != mine["all"]:
        bad.append("the loader changed the undamaged pictures")
    for k, ((t, heard, _, raw), (pts, hidden, md5)) in enumerate(zip(s, mine["sound"])):
        if hashlib.md5(raw).hexdigest() != md5:
            bad.append(f"sound {k}: other bytes")
        if hidden == heard:
            bad.append(f"sound {k}: hidden {hidden}, expected heard {heard}")
        if heard and abs(t - pts) > 1:
            bad.append(f"sound {k}: at {pts}, expected {float(t):.1f}")
    if side is not None and mine["sides"] != side[:len(mine["sides"])]:
        bad.append("side messages differ from the raw stream's")
    return bad


SOURCE = {"rate_23976": "sent_24000", "rate_25": "sent_25", "rate_60": "sent_60"}


def agree(folder: Path) -> dict:
    all_files = files(folder)
    listed = run("node", ROOT / "web/hybrid/mp4_list.mjs", *all_files).decode().splitlines()

    def one(x):
        f, mine = x
        raw = folder / f"{SOURCE.get(f.stem, 'sent')}.264"
        side = None
        if f.stem not in ("windows", "chrome", "b_frames", "b_frames_frag") and not f.stem.startswith("cut_"):
            sp = sei.AccessUnitSplitter()
            side = [(lambda s: s and [s.version, s.level, s.crc])(sei.read_side(a)) for a in sp.feed(raw.read_bytes()) + sp.flush()]
        mine = json.loads(mine)
        return f.name, {"pictures": len(mine.get("all", [])), "not_shown": sum(1 for u in mine.get("all", []) if u[2]), "sound_frames": len(mine.get("sound", [])), "not_heard": sum(1 for a in mine.get("sound", []) if a[1]),
                        "side_messages": sum(1 for s in mine.get("sides", []) if s), "differences": compare(f, mine, side)}
    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, zip(all_files, listed)))


# --- in the player ------------------------------------------------------------------------------------------------------

WEB = Path("C:/hybrid_scratch/web")
RESULTS = ROOT / "outputs/p20_hybrid_phase3"
SECONDS, GOP_S, CUT_AT = 24, 0.5, 2.3
DAMAGE = [(4.0, 5.0, "bits"), (8.0, 9.0, "overwritten"), (12.0, 13.0, "zeros"), (16.0, 16.5, "lengths")]


def pages() -> None:
    """From the 720p30 recording of the real sender that "Broken streams" used, undamaged, with new side
    messages: there the sender left the filter off for two thirds of the pictures, here every picture is
    filtered (light v2, true CRCs), which is more work. And the two streams of the exact reference."""
    import random
    units = sei.AccessUnitSplitter()
    es = run(*FFMPEG, "-i", WEB / "broken_source.ts", "-map", "0:v", "-c", "copy", "-t", SECONDS + 2, "-f", "h264", "-")
    aus = (units.feed(es) + units.flush())[:SECONDS * 30]
    aus = [b"".join(b"\0\0\0\1" + n for n in a.split(b"\0\0\0\1")[1:] if sei.read_side(b"\0\0\0\1" + n) is None) for a in aus]
    yuv = subprocess.Popen([*FFMPEG, "-f", "h264", "-i", "-", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    threading.Thread(target=lambda: (yuv.stdin.write(b"".join(aus)), yuv.stdin.close()), daemon=True).start()
    sched, levels, y = sei.SideSchedule(), [], 1280 * 720
    for i, a in enumerate(aus):
        f, level = yuv.stdout.read(y * 3 // 2), [5, 4, 6, 7, 3, 9, 1, 14][i // 7 % 8]
        if sched.due(sei.is_idr(a), level):
            aus[i] = sei.insert(a, sei.sei_nal(2, level, sei.frame_crc(f[:y], f[y:y * 5 // 4], f[y * 5 // 4:])))
        levels.append(level)
    if len(f) != y * 3 // 2 or yuv.stdout.read(1):
        raise RuntimeError("the pictures and the stream do not match")
    raw = WEB / "mp4_source.264"
    raw.write_bytes(b"".join(aus))

    def mux(video: Path, out: Path, sound: bool) -> None:
        run(sys.executable, ROOT / "scripts/hybrid_live.py", "mux", "--video", video, "--out", out, *(["--audio", "beeps"] if sound else []))
    mux(raw, WEB / "mp4_plain.mp4", True)
    mux(WEB / "player_light_720p.264", WEB / "mp4_exact_light.mp4", False)
    mux(WEB / "player_pilot_1080p_tampered.264", WEB / "mp4_exact_camera.mp4", False)
    run(*FFMPEG, "-i", WEB / "mp4_plain.mp4", "-c", "copy", "-movflags", "+frag_keyframe+delay_moov+default_base_moof", WEB / "mp4_frag.mp4")
    run(*FFMPEG, "-ss", CUT_AT, "-i", WEB / "mp4_plain.mp4", "-c", "copy", "-movflags", "+faststart", WEB / "mp4_cut.mp4")
    rng = random.Random(24)
    for name in ("plain", "frag"):                                       # only picture bytes are damaged
        b = bytearray((WEB / f"mp4_{name}.mp4").read_bytes())
        at = 0
        for k, (_, _, _, sample) in enumerate(packets_of(WEB / f"mp4_{name}.mp4")[0]):
            at = b.index(sample, 0 if name == "frag" else at)
            for start, end, kind in DAMAGE:
                if not start * 30 <= k < end * 30:
                    continue
                n = len(sample)
                if kind == "bits":
                    for _ in range(1 + n // 2000):
                        b[at + rng.randrange(n)] ^= 1 << rng.randrange(8)
                elif kind == "lengths":
                    b[at:at + 4] = rng.randbytes(4)
                else:
                    m = rng.randrange(1, min(n, 4000))
                    i = at + rng.randrange(n - m + 1)
                    b[i:i + m] = bytes(m) if kind == "zeros" else rng.randbytes(m)
        (WEB / f"mp4_{name}_broken.mp4").write_bytes(b)
    keys = [i for i, a in enumerate(aus) if sei.is_idr(a)]
    (WEB / "mp4_plan.json").write_text(json.dumps({"frames": len(aus), "levels": levels, "keys": keys, "damage": DAMAGE}), encoding="utf-8")
    print(len(aus), "pictures,", sum(x != 15 for x in levels), "to be filtered, keyframes", keys[:4])


def player(chip: str) -> bool:
    from hybrid_broken import chrome
    file = "decoder=software&stream=/scratch/"
    return chrome({f"mp4_{name}_{chip}": file + query for name, query in {
        "exact_light": "mp4_exact_light.mp4&mode=verify", "exact_camera": "mp4_exact_camera.mp4&mode=verify",
        "plain": "mp4_plain.mp4&seconds=12&beeps=1", "frag": "mp4_frag.mp4&seconds=12&beeps=1", "cut": "mp4_cut.mp4&seconds=12&beeps=1",
        "plain_broken": f"mp4_plain_broken.mp4&seconds={SECONDS}", "frag_broken": f"mp4_frag_broken.mp4&seconds={SECONDS}",
        "ts_exact_light": "player_light_720p.ts&mode=verify", "ts_works": "snd_file_colours_720p.ts&seconds=12&check=1"}.items()}, chip)


def nothing(out: Path) -> bool:
    import hybrid_h3 as h3
    cases = unplayable(WEB, WEB / "mp4_plain.mp4")
    server = subprocess.Popen([sys.executable, "web/hybrid/serve.py", "--results", str(h3.RESULTS)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    browser = subprocess.Popen([str(h3.CHROME), f"--user-data-dir={h3.CHROME_PROFILE}", *h3.CHROME_FLAGS, "--remote-debugging-port=9333", "--new-window", "about:blank"])
    try:
        r = run("node", ROOT / "scripts/hybrid_nothing.mjs", "9333", WEB, *[f.name for f, _ in cases.values()], timeout=200)
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(browser.pid)], capture_output=True)
        server.kill()
        (h3.RESULTS / "web_nothing_page.json").unlink(missing_ok=True)      # the pages' own reports
    got = json.loads(r)
    for x, (_, says) in zip(got, cases.values(), strict=True):
        x["passed"] = x["passed"] and says in x["says"]
        print("ok    " if x["passed"] else "FAILED", x["case"], x["seconds"] and round(x["seconds"], 1), x["says"])
    out.write_text(json.dumps(got, indent=1), encoding="utf-8")
    return all(x["passed"] for x in got)


def judge_page(name: str, r: dict, plan: dict) -> dict:
    """Pass marks 3 and 4 for one page's report: what is wrong (nothing: passed)."""
    if r.get("error"):
        return {"passed": False, "wrong": [r["error"]]}
    rows, wrong, first = r["frames"], [], round(CUT_AT * 30) if name.startswith("cut") else 0
    broken = "broken" in name
    # the picture's number in the undamaged stream, by its time
    at = [first + round(x["pts"] / 3000) for x in rows]
    should = [n < len(plan["levels"]) and plan["levels"][n] != 15 for n in at]
    ok = [True] * len(rows)
    if broken:                                         # from the damage on, to the next undamaged keyframe
        for start, end, _ in plan["damage"]:
            again = next(k for k in plan["keys"] if k >= round(end * 30))
            ok = [o and not round(start * 30) <= n < again for o, n in zip(ok, at)]
    good = [(x, n, s) for x, n, s, o in zip(rows, at, should, ok) if o]
    late = sum(x["drawn"] - x["due"] > 7 for x, _, _ in good)
    plain = [n for x, n, s in good if s and x["shown"] != "filter"]
    due = {n for n in range(first + r["warmup_frames"], first + (len(plan["levels"]) if broken else 360))}
    if broken:
        for start, end, _ in plan["damage"]:
            due -= set(range(round(start * 30), next(k for k in plan["keys"] if k >= round(end * 30))))
    else:                                              # the pictures decoded but not shown come before the untimed ones
        due = {n for n in due if n >= at[0]}
    missing = sorted(due - set(at))
    if late:
        wrong.append(f"{late} drawn over 7 ms from their sound")
    if r["counts"]["late"] and not broken:
        wrong.append(f"{r['counts']['late']} late")
    if len(plain) > (0.01 * len(good) if broken else 0):
        wrong.append(f"{len(plain)} not filtered: {plain[:5]}")
    other = [n for x, n, _ in good if n >= len(plan["levels"]) or x["level"] != plan["levels"][n]]      # the level tells which picture it is
    if other:
        wrong.append(f"{len(other)} are other pictures than their time says: {other[:5]}")
    if missing:
        wrong.append(f"{len(missing)} pictures not shown: {missing[:5]}")
    if r.get("errors"):
        wrong.append(str(r["errors"][:2]))
    out = {"pictures": len(rows), "judged": len(good), "filtered": sum(x["shown"] == "filter" for x, _, _ in good), "to_be_filtered": sum(s for _, _, s in good),
           "busy": len(plain), "worst_draw_ms": round(max(abs(x["drawn"] - x["due"]) for x, _, _ in good), 2), "decoder_errors": r["decoding"]["decoder_errors"], "gpu": r.get("gpu")}
    beeps = (r.get("audio") or {}).get("beeps")
    if beeps is not None:                              # one at every whole second of the source
        off = [min(abs(b / 90 + first / 30 * 1000 - 1000 * k) for k in range(SECONDS + 1)) for b in beeps]
        out |= {"beeps": len(beeps), "worst_beep_ms": round(max(off), 2)}
        if max(off) > 5 or len(beeps) < SECONDS - 3:
            wrong.append(f"beeps: {len(beeps)}, up to {max(off):.1f} ms off")
    return {"passed": not wrong, "wrong": wrong, **out}


def judge(out: Path) -> bool:
    import hybrid_player_check as check
    plan, got = json.loads((WEB / "mp4_plan.json").read_text()), {}
    web = lambda name: json.loads((RESULTS / f"web_mp4_{name}.json").read_text(encoding="utf-8"))      # noqa: E731
    streams = {"exact_light": ("player_light_720p.264", 1280, 720), "exact_camera": ("player_pilot_1080p_tampered.264", 1920, 1080)}
    known = {v: Path(p) for v, p in check.VERSIONS.items()}
    ref = {k: check.expected((WEB / f).read_bytes(), w, h, known) for k, (f, w, h) in streams.items()}
    for chip in ("rtx", "intel"):
        for name in ("exact_light", "exact_camera", "ts_exact_light"):
            c = check.compare(web(f"{name}_{chip}")["frames"], ref[name.removeprefix("ts_")])
            got[f"{name}_{chip}"] = {"passed": c["exact"], **c}
        for name in ("plain", "frag", "cut", "plain_broken", "frag_broken"):
            got[f"{name}_{chip}"] = judge_page(name, web(f"{name}_{chip}"), plan)
        r = web(f"ts_works_{chip}")
        worst = max(abs(x["drawn"] - x["due"]) for x in r["frames"])
        got[f"ts_works_{chip}"] = {"passed": r["counts"]["late"] == 0 and r["counts"]["busy"] == 0 and worst <= 7 and not r["errors"], "counts": r["counts"], "worst_draw_ms": round(worst, 2)}
    out.write_text(json.dumps(got, indent=1), encoding="utf-8")
    for name, x in got.items():
        print("PASSED" if x["passed"] else "FAILED", name, {k: v for k, v in x.items() if k not in ("passed", "gpu")})
    return all(x["passed"] for x in got.values())


def main() -> int:
    what, folder = sys.argv[1] if len(sys.argv) > 1 else "", Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if what == "pages":
        pages()
        return 0
    if what in ("player", "nothing", "judge") and folder:
        return 0 if {"player": lambda x: player(str(x)), "nothing": nothing, "judge": judge}[what](folder) else 1
    if what == "make":
        print(len(make(folder)), "files")
        return 0
    if what == "agree":
        r = agree(folder)
        for name, x in r.items():
            print("ok    " if not x["differences"] else "DIFFER", name, {k: v for k, v in x.items() if k != "differences"}, *x["differences"][:4])
        if len(sys.argv) > 3:
            Path(sys.argv[3]).write_text(json.dumps(r, indent=1), encoding="utf-8")
        return 0 if not any(x["differences"] for x in r.values()) else 1
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
