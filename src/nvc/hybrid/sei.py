"""The side message in the H.264 stream (docs/PLAN_hybrid.md, amendment 1b, "Side information and
the SEI message"), and the access-unit handling a live sender needs.

- The message is a `user_data_unregistered` SEI message (payload type 5) with UUID
  32808766-4699-4a86-a347-7cb10812ce53. Payload: 1 byte (model version in the high 4 bits; the
  level 0..14, or 15 for "off", in the low 4 bits), then the CRC-32 of the frame's decoded Y, U
  and V planes (big-endian).
- It is sent in the access unit of every IDR frame, and whenever the level differs from the
  previous access unit's in decode order. A frame without one keeps the last level.
- With corrections of the last layer (docs/PLAN_more_savings.md, step 2b) it is longer: 1 more
  byte (the number of the correction this frame uses; 0: none; + 128: it only comes along), the
  CRC-32 of everything behind the UUID, and the correction if one comes with it.
  `correction.message` writes that form, `Tracker` follows both.

`sei_nal` gives the same bytes as `scripts/hybrid_v2_eval.py`'s (the bytes gate H4 counted).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

UUID = bytes.fromhex("3280876646994a86a3477cb10812ce53")
OFF = 15
START = b"\x00\x00\x00\x01"


def _escape(rbsp: bytes) -> bytes:
    """Emulation prevention: 00 00 followed by a byte <= 3 gets a 03 in between."""
    out, zeros = bytearray(), 0
    for b in rbsp:
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def _unescape(nal: bytes) -> bytes:
    out, zeros = bytearray(), 0
    for b in nal:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def sei_nal(version: int, level: int, crc: int) -> bytes:
    """An Annex B SEI NAL unit (start code, header type 6, payload type 5, size, UUID, the
    version/level byte, CRC-32, trailing bits), emulation prevention applied."""
    payload = UUID + bytes([(version & 15) << 4 | (level & 15)]) + (crc & 0xFFFFFFFF).to_bytes(4, "big")
    rbsp = bytes([5, len(payload)]) + payload + b"\x80"
    return START + b"\x06" + _escape(rbsp)


@dataclass(frozen=True)
class Side:
    version: int
    level: int
    crc: int
    ident: int = 0               # the correction this frame uses; 0: none; + LATER: it only comes along
    data: bytes = b""            # a correction that comes with it


MAX_CORRECTION = 4096            # bytes; a longer one is not ours
LATER = 128
DAMAGED = Side(15, OFF, 0)       # a message of ours that cannot be believed: `is DAMAGED`


def _side(body: bytes) -> Side | None:
    """Our message's payload: 21 bytes, or 26 and a correction (or none) with a right CRC-32."""
    n = len(body)
    if body[:16] != UUID:
        return None
    if n != 21 and not (26 <= n <= 26 + MAX_CORRECTION
                        and zlib.crc32(body[26:], zlib.crc32(body[16:22])) == int.from_bytes(body[22:26], "big")):
        return DAMAGED
    return Side(body[16] >> 4, body[16] & 15, int.from_bytes(body[17:21], "big"), body[21] if n > 21 else 0, body[26:])


def _remains(au: bytes) -> bool:
    """Whether what stands in front of the picture holds at least half of our UUID."""
    end = min([len(au), 8192, *(i + 64 for i in _slices(au))])
    a = np.frombuffer(au, np.uint8, end)
    if end < 16:
        return False
    return bool((sum((a[k:end - 15 + k] == UUID[k]).astype(np.uint8) for k in range(16)) >= 8).any())


def _slices(au: bytes):
    """Where the picture's NAL units start (their header bytes)."""
    i = au.find(b"\x00\x00\x01")
    while 0 <= i < len(au) - 3:
        if au[i + 3] & 0x1F in (1, 5):
            yield i + 3
            return
        i = au.find(b"\x00\x00\x01", i + 3)


def parse_sei(nal: bytes) -> Side | None:
    """Our message from one SEI NAL unit (header byte included, no start code), or None. Never
    raises on malformed input: it walks the SEI messages with bounds checks and ignores the
    others."""
    if not nal or nal[0] & 0x1F != 6:
        return None
    data = _unescape(nal[1:])
    i, n = 0, len(data)
    while i < n and data[i] != 0x80:
        ptype = 0
        while i < n and data[i] == 0xFF:
            ptype += 255
            i += 1
        if i >= n:
            return None
        ptype += data[i]
        i += 1
        size = 0
        while i < n and data[i] == 0xFF:
            size += 255
            i += 1
        if i >= n:
            return None
        size += data[i]
        i += 1
        if i + size > n:
            return None
        body = data[i:i + size]
        i += size
        if ptype == 5:
            side = _side(body)
            if side is not None:
                return side
    return None


@dataclass(frozen=True)
class Tracked:
    """What the filter is to do from an access unit on. `unknown`: the message is damaged or names a
    correction the player does not have, so the decoded frame is shown (level OFF)."""
    version: int
    level: int
    ident: int = 0
    data: bytes = b""
    unknown: bool = False


class Tracker:
    """Follows the messages in decode order (web/hybrid/sei.js, `LevelTracker`, is the same). A
    correction stays, under its number and for its filter version, until another one comes or a
    keyframe's message comes without one."""

    def __init__(self) -> None:
        self.held: tuple[int, int, bytes] | None = None      # (version, number, coded correction)
        self.now: Tracked | None = None

    def next(self, side: Side | None, key: bool) -> Tracked | None:
        if side is not None:
            number, uses = side.ident % LATER, side.ident if side.ident < LATER else 0
            if side.data and number:
                self.held = (side.version, number, side.data)
            elif key:
                self.held = None
            mine = self.held[2] if self.held and self.held[:2] == (side.version, uses) else b""
            unknown = side is DAMAGED or bool(uses and not mine)
            self.now = Tracked(side.version, OFF if unknown else side.level, uses, mine, unknown)
        return self.now


def nal_type(nal: bytes) -> int:
    return nal[0] & 0x1F


def split_nals(au: bytes) -> list[bytes]:
    """NAL units of an Annex B byte string (start codes and trailing zeros removed; none is empty)."""
    starts, i, n = [], 0, len(au)
    while i < n - 2:
        if au[i] == 0 and au[i + 1] == 0 and au[i + 2] == 1:
            starts.append(i + 3)
            i += 3
        else:
            i += 1
    out = []
    for k, s in enumerate(starts):
        end = starts[k + 1] - 3 if k + 1 < len(starts) else n
        while end > s and au[end - 1] == 0:
            end -= 1
        if end > s:
            out.append(au[s:end])
    return out


def is_idr(au: bytes) -> bool:
    return any(nal_type(n) == 5 for n in split_nals(au))


def read_side(au: bytes) -> Side | None:
    for nal in split_nals(au):
        if nal_type(nal) == 6:
            side = parse_sei(nal)
            if side is not None:
                return side
    return DAMAGED if _remains(au) else None


def insert(au: bytes, sei: bytes) -> bytes:
    """`au` with the SEI NAL unit `sei` (start code included) placed right before its first
    slice: after any access unit delimiter, parameter sets and other SEI messages, as H.264
    requires SEI messages to precede the picture's first VCL NAL unit."""
    out = bytearray()
    placed = False
    for nal in split_nals(au):
        if not placed and nal_type(nal) in (1, 5):
            out += sei
            placed = True
        out += START + nal
    if not placed:
        raise ValueError("access unit without a slice")
    return bytes(out)


def frame_crc(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> int:
    """CRC-32 of the decoded Y, U and V planes, in that order (as one flat 4:2:0 frame)."""
    c = zlib.crc32(np.ascontiguousarray(y))
    c = zlib.crc32(np.ascontiguousarray(u), c)
    return zlib.crc32(np.ascontiguousarray(v), c)


class SideSchedule:
    """When the sender sends the message: at every IDR access unit and whenever the level
    differs from the previous access unit's, in decode order."""

    def __init__(self) -> None:
        self.last: int | None = None

    def due(self, idr: bool, level: int) -> bool:
        send = idr or level != self.last
        self.last = level
        return send


class AccessUnitSplitter:
    """Incremental Annex B -> access units, with the player's rule (web/hybrid/filter.js,
    `accessUnits`): a new access unit starts at an AUD, SPS, PPS or SEI NAL unit after a slice,
    or at a slice whose first_mb_in_slice is 0 after a slice. A NAL unit is complete when the
    next start code arrives, so an access unit is emitted when the next one begins (one frame
    later in a live stream), and the last one by `flush`."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.scan = 0                # where to look for the next start code
        self.nal_start: int | None = None
        self.current: list[bytes] = []
        self.has_slice = False

    def _nal(self, nal: bytes) -> bytes | None:
        """Add one complete NAL unit; returns a finished access unit if this NAL starts a new one."""
        while nal and nal[-1] == 0:
            nal = nal[:-1]
        if not nal:
            return None
        t = nal_type(nal)
        is_slice = t in (1, 5)
        first_mb0 = is_slice and len(nal) > 1 and bool(nal[1] & 0x80)
        done = None
        if self.has_slice and ((is_slice and first_mb0) or t in (6, 7, 8, 9)):
            done = b"".join(START + x for x in self.current)
            self.current, self.has_slice = [], False
        self.current.append(nal)
        if is_slice:
            self.has_slice = True
        return done

    def feed(self, data: bytes) -> list[bytes]:
        self.buf += data
        out = []
        b = self.buf
        i = max(self.scan, 0)
        while i + 2 < len(b):
            if b[i] == 0 and b[i + 1] == 0 and b[i + 2] == 1:
                if self.nal_start is not None:
                    au = self._nal(bytes(b[self.nal_start:i]))
                    if au is not None:
                        out.append(au)
                self.nal_start = i + 3
                i += 3
            else:
                i += 1
        self.scan = max(len(b) - 2, 0)
        # drop what is no longer needed
        keep = self.nal_start if self.nal_start is not None else self.scan
        if keep > 1 << 20:
            del self.buf[:keep]
            self.scan -= keep
            self.nal_start = None if self.nal_start is None else self.nal_start - keep
        return out

    def flush(self) -> list[bytes]:
        out = []
        if self.nal_start is not None:
            au = self._nal(bytes(self.buf[self.nal_start:]))
            if au is not None:
                out.append(au)
            self.nal_start = None
        if self.current and self.has_slice:
            out.append(b"".join(START + x for x in self.current))
        self.current, self.has_slice = [], False
        self.buf = bytearray()
        self.scan = 0
        return out
