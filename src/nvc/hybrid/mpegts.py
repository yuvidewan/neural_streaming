"""Putting live sound into the live video's MPEG-TS (docs/PLAN_hybrid.md, phase 3, live sound).

Picture and sound are muxed by two separate ffmpeg processes, so that neither waits for the other
(one ffmpeg with both inputs held each frame back for the sound: one frame time always, and as
long as the sound stalled). The sound's packets go into the video's stream on a PID of their own;
the stream's table of contents, the PMT, is rewritten to list them."""

from __future__ import annotations

PACKET = 188
AAC_ADTS = 0x0F                      # stream type: AAC in ADTS frames


def pid(packet: bytes) -> int:
    return ((packet[1] & 0x1F) << 8) | packet[2]


def crc32_mpeg(data: bytes) -> int:
    """The CRC-32 of MPEG-TS tables (polynomial 0x04C11DB7, not reflected, no final XOR)."""
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7 if crc & 0x80000000 else crc << 1) & 0xFFFFFFFF
    return crc


def pmt_pid(pat: bytes) -> int:
    """The PMT's PID from a PAT packet with one program."""
    s = 5 + pat[4]                                   # after the header and the pointer field
    return ((pat[s + 10] & 0x1F) << 8) | pat[s + 11]


def add_stream(pmt: bytes, es_pid: int, stream_type: int = AAC_ADTS) -> bytes:
    """A PMT packet (one section, no adaptation field, as ffmpeg writes it) that also lists the
    elementary stream `es_pid`."""
    if len(pmt) != PACKET or (pmt[3] >> 4) & 3 != 1 or not pmt[1] & 0x40:
        raise ValueError("not a PMT packet with one whole section")
    s = 5 + pmt[4]
    length = ((pmt[s + 1] & 0x0F) << 8) | pmt[s + 2]
    end = s + 3 + length                             # after the section's CRC
    if pmt[s] != 2 or end + 5 > PACKET:
        raise ValueError("not a PMT, or no room for another stream")
    section = bytearray(pmt[s:end - 4])
    section += bytes([stream_type, 0xE0 | es_pid >> 8, es_pid & 0xFF, 0xF0, 0x00])
    length += 5
    section[1] = (section[1] & 0xF0) | length >> 8
    section[2] = length & 0xFF
    out = pmt[:s] + bytes(section) + crc32_mpeg(section).to_bytes(4, "big")
    return out + b"\xff" * (PACKET - len(out))


class Packets:
    """Whole 188-byte packets from a byte stream that comes in pieces of any size."""

    def __init__(self) -> None:
        self.rest = b""

    def __call__(self, chunk: bytes) -> list[bytes]:
        data = self.rest + chunk
        n = len(data) - len(data) % PACKET
        self.rest = data[n:]
        return [data[i:i + PACKET] for i in range(0, n, PACKET)]
