"""The side message and access units (src/nvc/hybrid/sei.py)."""

from __future__ import annotations

import hashlib
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nvc.hybrid import sei

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")


def test_same_bytes_as_the_h4_scoring_code():
    import hybrid_v2_eval as ev
    rng = random.Random(1)
    cases = [(6, 3, 0), (1, 15, 0xFFFFFFFF), (2, 0, 0x00000001), (7, 14, 0x00000300), (3, 5, 0x03000000)]
    cases += [(rng.randrange(16), rng.randrange(16), rng.randrange(1 << 32)) for _ in range(200)]
    for version, level, crc in cases:
        assert sei.sei_nal(version, level, crc) == ev.sei_nal(version, level, crc)


def test_parse_round_trip_and_emulation_prevention():
    for version, level, crc in [(6, 3, 0), (1, 15, 0), (2, 0, 0x00000003), (0, 0, 0x00000000)]:
        nal = sei.sei_nal(version, level, crc)
        body = nal[4:]
        assert b"\x00\x00\x00" not in body and b"\x00\x00\x01" not in body
        assert sei.parse_sei(body) == sei.Side(version, level, crc)


def test_parse_never_raises_on_junk():
    rng = random.Random(7)
    good = sei.sei_nal(6, 9, 0x12345678)[4:]
    for _ in range(3000):
        kind = rng.randrange(3)
        if kind == 0:
            data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 40)))
        elif kind == 1:
            data = good[:rng.randrange(len(good) + 1)]
        else:
            b = bytearray(good)
            b[rng.randrange(len(b))] = rng.randrange(256)
            data = bytes(b)
        side = sei.parse_sei(data)
        assert side is None or isinstance(side, sei.Side)
    assert sei.parse_sei(b"") is None and sei.parse_sei(b"\x65abc") is None


def test_schedule_idr_and_level_changes():
    s = sei.SideSchedule()
    plan = [(True, 3), (False, 3), (False, 4), (False, 4), (True, 4), (False, 15), (False, 15)]
    assert [s.due(i, l) for i, l in plan] == [True, False, True, False, True, True, False]


def _stream(frames=40, w=64, h=48, gop=10, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (h * 3 // 2, w), dtype=np.uint8)
    raw = b"".join(np.roll(base, i, 1).tobytes() for i in range(frames))
    return subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                           "-c:v", "libx264", "-bf", "0", "-g", str(gop), "-pix_fmt", "yuv420p",
                           "-f", "h264", "-"], input=raw, capture_output=True, check=True).stdout


def _decode(stream: bytes, w=64, h=48) -> list[str]:
    out = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "-",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], input=stream,
                         capture_output=True, check=True).stdout
    n = w * h * 3 // 2
    return [hashlib.sha256(out[i:i + n]).hexdigest() for i in range(0, len(out), n)]


@needs_ffmpeg
def test_splitter_in_chunks_matches_whole_and_counts_frames():
    stream = _stream()
    whole = sei.AccessUnitSplitter()
    aus = whole.feed(stream) + whole.flush()
    assert len(aus) == 40 and sum(sei.is_idr(a) for a in aus) == 4
    rng = random.Random(3)
    for _ in range(5):
        sp, got, i = sei.AccessUnitSplitter(), [], 0
        while i < len(stream):
            k = rng.randrange(1, 900)
            got += sp.feed(stream[i:i + k])
            i += k
        got += sp.flush()
        assert got == aus


@needs_ffmpeg
def test_inserted_messages_change_no_decoded_picture():
    stream = _stream()
    sp = sei.AccessUnitSplitter()
    aus = sp.feed(stream) + sp.flush()
    sched = sei.SideSchedule()
    out, sent = [], []
    for i, au in enumerate(aus):
        level = (i // 7) % 16
        if sched.due(sei.is_idr(au), level):
            au = sei.insert(au, sei.sei_nal(6, level, 1000 + i))
            sent.append(i)
        out.append(au)
        side = sei.read_side(au)
        assert (side is not None) == (i in sent)
        if side:
            assert side == sei.Side(6, level, 1000 + i)
    new = b"".join(out)
    assert _decode(new) == _decode(stream)
    sp2 = sei.AccessUnitSplitter()
    assert len(sp2.feed(new) + sp2.flush()) == 40          # the player's splitter sees 40 frames
    assert sent[0] == 0 and 10 in sent and 20 in sent


def test_frame_crc_is_the_flat_frame_crc():
    import zlib
    rng = np.random.default_rng(2)
    y = rng.integers(0, 256, (8, 12), dtype=np.uint8)
    u = rng.integers(0, 256, (4, 6), dtype=np.uint8)
    v = rng.integers(0, 256, (4, 6), dtype=np.uint8)
    assert sei.frame_crc(y, u, v) == zlib.crc32(np.concatenate([y.ravel(), u.ravel(), v.ravel()]).tobytes())


def test_the_longer_message():
    """docs/PLAN_more_savings.md, step 2b: the number of a correction, and one that comes with it."""
    from nvc.hybrid.correction import message
    data = bytes(range(200)) + b"\x00\x00\x01\x00\x00\x03"
    for ident, more in ((0, b""), (5, b""), (5, data), (5 + sei.LATER, data)):
        assert sei.parse_sei(message(9, 4, 0xDEADBEEF, ident, more)[4:]) == sei.Side(9, 4, 0xDEADBEEF, ident, more)
    assert sei.parse_sei(message(9, 4, 1, 5, bytes(sei.MAX_CORRECTION))[4:]).data == bytes(sei.MAX_CORRECTION)
    assert sei.parse_sei(message(9, 4, 1, 5, bytes(sei.MAX_CORRECTION + 1))[4:]) is sei.DAMAGED


def test_any_damage_to_the_longer_message_is_noticed():
    from nvc.hybrid.correction import message
    rng = random.Random(8)
    au = sei.START + b"\x09\xf0" + sei.START + b"\x65" + bytes(rng.randrange(1, 256) for _ in range(300))
    for data in (b"", bytes(rng.randrange(256) for _ in range(300))):
        msg = message(9, 4, 0x01020304, 5, data)
        whole = sei.insert(au, msg)
        at = whole.index(msg)
        assert sei.read_side(whole) == sei.Side(9, 4, 0x01020304, 5, data) and sei.read_side(au) is None
        for k in range(8 * len(msg)):                          # every single bit, start code and header too
            b = bytearray(whole)
            b[at + k // 8] ^= 1 << k % 8
            got = sei.read_side(bytes(b))
            assert got is sei.DAMAGED or got == sei.Side(9, 4, 0x01020304, 5, data), k
        for _ in range(300):                                   # up to 8 bytes in a row
            b, k = bytearray(whole), rng.randrange(len(msg))
            for j in range(k, min(len(msg), k + rng.randrange(1, 9))):
                b[at + j] = rng.randrange(256)
            got = sei.read_side(bytes(b))
            assert got is sei.DAMAGED or got == sei.Side(9, 4, 0x01020304, 5, data), k
    old = sei.insert(au, sei.sei_nal(9, 4, 7))
    assert sei.read_side(old.replace(sei.UUID, sei.UUID[:3] + b"\x55" + sei.UUID[4:])) is sei.DAMAGED


def test_tracker_follows_corrections():
    S, T = sei.Side, sei.Tracked
    t = sei.Tracker()
    assert t.next(None, True) is None
    assert t.next(S(9, 3, 0), True) == T(9, 3)                 # a message of before
    assert t.next(S(9, 3, 0, 1, b"aa"), False) == T(9, 3, 1, b"aa")
    assert t.next(None, False) == T(9, 3, 1, b"aa")
    assert t.next(S(9, 4, 0, 0), False) == T(9, 4) and t.next(S(9, 4, 0, 1), False) == T(9, 4, 1, b"aa")
    assert t.next(S(9, 4, 0, 2), False) == T(9, 15, 2, unknown=True)            # not here: the decoded picture
    assert t.next(S(9, 4, 0, 1), False) == T(9, 4, 1, b"aa")   # the old one is still kept
    assert t.next(S(8, 4, 0, 1), False) == T(8, 15, 1, unknown=True)            # another filter's
    assert t.next(sei.DAMAGED, False) == T(15, 15, unknown=True) == t.next(None, False)
    assert t.next(S(9, 4, 0, 1), False) == T(9, 4, 1, b"aa")
    assert t.next(S(9, 5, 0, 2 + sei.LATER, b"bb"), True) == T(9, 5)            # comes along, not used here
    assert t.next(S(9, 5, 0, 2), False) == T(9, 5, 2, b"bb")
    assert t.next(None, True) == T(9, 5, 2, b"bb")             # a keyframe without a message
    assert t.next(S(9, 5, 0, 0), True) == T(9, 5) and t.next(S(9, 5, 0, 2), False).unknown      # cleared
    assert t.next(S(9, 5, 0, 3, b"cc"), False).data == b"cc"
    assert t.next(sei.DAMAGED, True).unknown and t.next(S(9, 5, 0, 3), False).unknown           # cleared
