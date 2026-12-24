"""MP4 files in the web player (docs/PLAN_hybrid.md, "MP4 files"): the player's reader (web/hybrid/mp4.js,
source.js) against ffprobe, damaged files, and files that cannot be played."""

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_mp4 as mp4  # noqa: E402

pytestmark = pytest.mark.skipif(not (shutil.which("node") and shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs node and ffmpeg")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("mp4")
    mp4.make(d)
    return d


def read(*files) -> list[dict]:
    r = subprocess.run(["node", ROOT / "web/hybrid/mp4_list.mjs", *files], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return [json.loads(x) for x in r.stdout.splitlines()]


def test_every_picture_and_sound_frame_as_ffprobe_reads_them(folder):
    got = mp4.agree(folder)
    assert len(got) >= 24
    assert {name: x["differences"] for name, x in got.items() if x["differences"]} == {}
    assert got["cut_start.mp4"]["not_shown"] > 0 and got["middle_out.mp4"]["not_shown"] == 21
    assert got["end.mp4"]["side_messages"] == 17


def test_the_comparison_notices_a_difference(folder):
    f = folder / "end.mp4"
    mine = read(f)[0]
    assert mp4.compare(f, mine, None) == []
    for change in (lambda m: m["all"][5].__setitem__(0, m["all"][5][0] + 2), lambda m: m["all"][5].__setitem__(2, True),
                   lambda m: m["all"][5].__setitem__(3, "0" * 32), lambda m: m["sound"][9].__setitem__(0, m["sound"][9][0] + 2),
                   lambda m: m["sound"][0].__setitem__(1, False), lambda m: m["all"].pop()):
        other = json.loads(json.dumps(mine))
        change(other)
        assert mp4.compare(f, other, None)


def test_damaged_files_play_or_say_why(folder):
    files = ",".join(str(folder / f"{x}.mp4") for x in ("front", "end", "frag_moof", "frag_short", "b_frames", "cut_start", "sets_in_index"))
    r = subprocess.run(["node", ROOT / "web/hybrid/broken_node.mjs", files, "0", "3000"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    for part in ("exact", "picky", "failing"):
        x = got[part]
        assert x["cases"] == 1000 and x["unfinished"] == 0 and x["failures"] == []
    assert got["exact"]["checked"] > 150 and got["picky"]["decoder_errors"] > 100
    assert 0 < got["exact"]["refused"] < 400


def test_a_cut_off_file_plays_as_far_as_it_goes(folder, tmp_path):
    files = {}
    for name in ("front", "frag_moof", "end"):
        b = (folder / f"{name}.mp4").read_bytes()
        files[name] = tmp_path / f"{name}.mp4"
        files[name].write_bytes(b[:len(b) * 6 // 10])
    front, frag, end = read(*files.values())
    assert 40 < len(front["units"]) < 70 and front["damage"]["missing_samples"] > 0
    assert 30 < len(frag["units"]) < 70
    assert end["error"] == "this MP4 file is incomplete: its index is missing"


def test_files_that_cannot_be_played_say_what_is_wrong(folder, tmp_path):
    cases = mp4.unplayable(tmp_path, folder / "end.mp4")
    got = {Path(x["file"]).stem: x for x in read(*[f for f, _ in cases.values()])}
    for name, (f, says) in cases.items():
        assert got[f.stem].get("error", "played") and says in got[f.stem].get("error", "played"), (name, got[f.stem].get("error"))
        assert "stack" not in got[f.stem]


def test_a_wait_of_over_ten_seconds_needs_a_second_number(folder, tmp_path):
    """One damaged step in the index of a file without real pauses is not believed; real pauses are."""
    b = bytearray((folder / "front.mp4").read_bytes())
    i = b.index(b"stts") + 4
    assert struct.unpack(">II", b[i + 4:i + 12]) == (1, 90)
    b[i + 12:i + 16] = struct.pack(">I", 40 * 90000)
    f = tmp_path / "slow.mp4"
    f.write_bytes(b)
    slow, uneven, frag = read(f, folder / "uneven.mp4", folder / "uneven_frag.mp4")
    assert slow["damage"]["shortened_pauses"] == 89 and slow["end"] - slow["start"] == 90 * 3000
    # damage that hits two numbers at once (both came out of 100,800 randomly damaged files): the movie's clock,
    # in which two of the lengths are counted, and a step; the last fragment's start, of picture and sound
    i = b.index(b"mvhd")
    b[i:i + 4] = b"nvhd"
    f.write_bytes(b)
    late = bytearray((folder / "frag_short.mp4").read_bytes())
    for k in (late.rindex(b"tfdt"), late.rindex(b"tfdt", 0, late.rindex(b"tfdt"))):
        late[k + 8:k + 16] = struct.pack(">Q", 2 ** 50 + k)
    (tmp_path / "late.mp4").write_bytes(late)
    unit = bytearray((folder / "frag_short.mp4").read_bytes())             # the unit of all the pictures' times: 1/7 s
    k = unit.index(b"mdhd")
    assert struct.unpack(">I", unit[k + 16:k + 20]) == (90000,)
    unit[k + 16:k + 20] = struct.pack(">I", 7)
    (tmp_path / "unit.mp4").write_bytes(unit)
    for x in read(f, tmp_path / "late.mp4", tmp_path / "unit.mp4"):
        p = [u[0] for u in x["units"] if not u[2]]
        assert len(p) == 90 and max(b - a for a, b in zip(p, p[1:])) <= 900000 and x["damage"]["shortened_pauses"] > 0
    for x in (uneven, frag):
        p = [u[0] for u in x["units"]]
        assert max(b - a for a, b in zip(p, p[1:])) == 1083000 and x["damage"]["shortened_pauses"] == 0


def test_false_numbers_in_the_index(folder, tmp_path):
    """Built directly, because random damage seldom hits them: samples that lie on top of each other, a box
    that is 0 bytes long, a picture's length that does not fit, more entries than the table has."""
    good = (folder / "front.mp4").read_bytes()

    def variant(name, change):
        b = bytearray(good)
        change(b)
        (tmp_path / f"{name}.mp4").write_bytes(b)
        return tmp_path / f"{name}.mp4"

    def on_top(b):                                          # every picture 60,000 bytes long
        i = b.index(b"stsz") + 4
        assert struct.unpack(">II", b[i + 4:i + 12]) == (0, 90)
        b[i + 12:i + 12 + 360] = struct.pack(">I", 60000) * 90

    def zero_long(b):                                       # size 1: the real size follows, and it is 0
        i = b.index(b"udta") - 4
        b[i:i + 4] = struct.pack(">I", 1)
        b[i + 8:i + 16] = bytes(8)

    def table(name, to_count=8):
        def change(b):
            i = b.index(name) + to_count
            b[i:i + 4] = b"\xff" * 4
        return change
    whole = read(folder / "front.mp4")[0]
    at = good.index(mp4.packets_of(folder / "front.mp4")[0][20][3])        # picture 20: its first length
    files = [variant("on_top", on_top), variant("zero_long", zero_long), variant("length", lambda b: b.__setitem__(slice(at, at + 4), b"\0\xff\xff\xff")), variant("stsz", table(b"stsz", 12)),
             *(variant(n.decode(), table(n)) for n in (b"stts", b"stsc", b"stco", b"elst"))]
    on, zero, length, *tables = read(*files)
    assert on["given"] - on["damage"]["sets"] <= len(good)
    assert zero["all"] == whole["all"]
    assert length["damage"]["damaged_samples"] == 1 and length["marked"] == [20]
    assert length["all"][:20] + length["all"][21:] == whole["all"][:20] + whole["all"][21:]
    for x in tables:
        assert x["all"] == whole["all"]


def test_mux_writes_mp4_with_the_index_in_front(folder, tmp_path):
    out = tmp_path / "muxed.mp4"
    r = subprocess.run([sys.executable, ROOT / "scripts/hybrid_live.py", "mux", "--video", folder / "sent.264", "--out", out, "--audio", "beeps"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    kinds = [k for k, *_ in mp4.boxes(out.read_bytes())]
    assert kinds.index(b"moov") < kinds.index(b"mdat")
    got = read(out)[0]
    assert got["container"] == "mp4" and len(got["units"]) == 90 and sum(1 for s in got["sides"] if s) == 17 and got["config"]["sampleRate"] == 48000
