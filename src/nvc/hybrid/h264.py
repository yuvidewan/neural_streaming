"""A minimal H.264 (Annex B) header reader: per picture, its slice type and QP, in display order.

Gate H1 of docs/PLAN_hybrid.md (amendment 1a) needs each frame's QP from the bitstream itself,
so the sender's level rule works for any encoder (x264, NVENC, Quick Sync). A frame's QP is the
mean over its slices of 26 + pic_init_qp_minus26 + slice_qp_delta.

Only what is needed to reach slice_qp_delta is parsed. Supported: progressive frames (no field
pictures), one slice group, picture order count types 0 and 2. Anything else raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SLICE_TYPES = {0: "P", 1: "B", 2: "I", 3: "SP", 4: "SI"}
HEADER_BYTES = 4096            # far more than a slice header can take; the rest of a slice is not read
HIGH_PROFILES = {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0                                       # bit position

    def u(self, n: int) -> int:
        value = 0
        for _ in range(n):
            byte = self.data[self.pos >> 3]
            value = (value << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return value

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("bad Exp-Golomb code")
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self) -> int:
        k = self.ue()
        return (k + 1) // 2 if k & 1 else -(k // 2)


def start_codes(stream: bytes) -> list[int]:
    """Where the NAL units begin: the positions right after each 00 00 01."""
    starts, i = [], stream.find(b"\0\0\1")
    while i >= 0:
        starts.append(i + 3)
        i = stream.find(b"\0\0\1", i + 3)
    return starts


def nal_units(stream: bytes) -> list[bytes]:
    """Split an Annex B byte stream into NAL units (start codes removed, emulation prevention
    bytes still in)."""
    units, n = [], len(stream)
    starts = start_codes(stream)
    for k, s in enumerate(starts):
        end = starts[k + 1] - 3 if k + 1 < len(starts) else n
        while end > s and stream[end - 1] == 0:            # trailing zeros / 4-byte start codes
            end -= 1
        units.append(stream[s:end])
    return units


def rbsp(nal: bytes) -> bytes:
    """Remove emulation prevention bytes (00 00 03 -> 00 00)."""
    out, zeros = bytearray(), 0
    for b in nal:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def _skip_scaling_list(r: BitReader, size: int) -> None:
    last, nxt = 8, 8
    for _ in range(size):
        if nxt != 0:
            nxt = (last + r.se() + 256) % 256
        last = nxt if nxt != 0 else last


@dataclass
class Sps:
    separate_colour_plane: bool
    chroma_format_idc: int
    log2_max_frame_num: int
    poc_type: int
    log2_max_poc_lsb: int
    frame_mbs_only: bool


@dataclass
class Pps:
    sps_id: int
    cabac: bool
    bottom_field_pic_order_present: bool
    num_ref_idx_l0_default: int
    num_ref_idx_l1_default: int
    weighted_pred: bool
    weighted_bipred_idc: int
    pic_init_qp: int
    redundant_pic_cnt_present: bool


def parse_sps(r: BitReader) -> tuple[int, Sps]:
    profile = r.u(8)
    r.u(16)                                                # constraint flags, level
    sps_id = r.ue()
    chroma, separate = 1, False
    if profile in HIGH_PROFILES:
        chroma = r.ue()
        if chroma == 3:
            separate = bool(r.u(1))
        r.ue()                                             # bit depth luma
        r.ue()                                             # bit depth chroma
        r.u(1)                                             # transform bypass
        if r.u(1):                                         # seq_scaling_matrix_present
            for i in range(8 if chroma != 3 else 12):
                if r.u(1):
                    _skip_scaling_list(r, 16 if i < 6 else 64)
    log2_max_frame_num = r.ue() + 4
    poc_type = r.ue()
    log2_max_poc_lsb = 0
    if poc_type == 0:
        log2_max_poc_lsb = r.ue() + 4
    elif poc_type == 1:
        raise NotImplementedError("picture order count type 1")
    r.ue()                                                 # max_num_ref_frames
    r.u(1)                                                 # gaps allowed
    r.ue()                                                 # width in MBs - 1
    r.ue()                                                 # height in map units - 1
    frame_mbs_only = bool(r.u(1))
    return sps_id, Sps(separate, chroma, log2_max_frame_num, poc_type, log2_max_poc_lsb,
                       frame_mbs_only)


def parse_pps(r: BitReader) -> tuple[int, Pps]:
    pps_id = r.ue()
    sps_id = r.ue()
    cabac = bool(r.u(1))
    bottom = bool(r.u(1))
    if r.ue() != 0:
        raise NotImplementedError("slice groups")
    l0 = r.ue() + 1
    l1 = r.ue() + 1
    weighted_pred = bool(r.u(1))
    weighted_bipred = r.u(2)
    pic_init_qp = 26 + r.se()
    r.se()                                                 # pic_init_qs
    r.se()                                                 # chroma_qp_index_offset
    r.u(1)                                                 # deblocking control present
    r.u(1)                                                 # constrained intra pred
    redundant = bool(r.u(1))
    return pps_id, Pps(sps_id, cabac, bottom, l0, l1, weighted_pred, weighted_bipred,
                       pic_init_qp, redundant)


@dataclass
class Picture:
    decode_index: int
    slice_type: str
    qp: float                      # mean slice QP
    poc: int
    idr_period: int                # count of IDR pictures seen so far (output order resets)
    slices: int


def _ref_list_modification(r: BitReader) -> None:
    if r.u(1):
        while True:
            idc = r.ue()
            if idc == 3:
                break
            r.ue()


def _pred_weight_table(r: BitReader, sps: Sps, l0: int, l1: int, is_b: bool) -> None:
    r.ue()                                                 # luma log2 denom
    chroma = sps.chroma_format_idc != 0 and not sps.separate_colour_plane
    if chroma:
        r.ue()
    for count in ([l0, l1] if is_b else [l0]):
        for _ in range(count):
            if r.u(1):
                r.se()
                r.se()
            if chroma and r.u(1):
                for _ in range(4):
                    r.se()


def parse_stream(stream: bytes) -> list[Picture]:
    """Pictures of an Annex B H.264 stream in display order."""
    spss: dict[int, Sps] = {}
    ppss: dict[int, Pps] = {}
    pictures: list[Picture] = []
    current: dict | None = None
    prev_msb = prev_lsb = 0
    prev_frame_num = 0
    frame_num_offset = 0
    idr_period = -1

    def close() -> None:
        if current is not None:
            pictures.append(Picture(len(pictures), current["type"],
                                    sum(current["qps"]) / len(current["qps"]), current["poc"],
                                    current["idr_period"], len(current["qps"])))

    for nal in nal_units(stream):
        if not nal:
            continue
        header = nal[0]
        ref_idc = (header >> 5) & 3
        kind = header & 31
        if kind == 7:
            sps_id, sps = parse_sps(BitReader(rbsp(nal[1:])))
            spss[sps_id] = sps
            continue
        if kind == 8:
            pps_id, pps = parse_pps(BitReader(rbsp(nal[1:])))
            ppss[pps_id] = pps
            continue
        if kind not in (1, 5):
            continue
        r = BitReader(rbsp(nal[1:1 + HEADER_BYTES]))
        first_mb = r.ue()
        slice_type = r.ue() % 5
        pps = ppss[r.ue()]
        sps = spss[pps.sps_id]
        if sps.separate_colour_plane:
            r.u(2)
        frame_num = r.u(sps.log2_max_frame_num)
        if not sps.frame_mbs_only and r.u(1):
            raise NotImplementedError("field pictures")
        idr = kind == 5
        if idr:
            r.ue()                                         # idr_pic_id
        poc_lsb = 0
        if sps.poc_type == 0:
            poc_lsb = r.u(sps.log2_max_poc_lsb)
            if pps.bottom_field_pic_order_present:
                r.se()
        if pps.redundant_pic_cnt_present:
            r.ue()
        is_b = slice_type == 1
        if is_b:
            r.u(1)                                         # direct_spatial_mv_pred
        l0, l1 = pps.num_ref_idx_l0_default, pps.num_ref_idx_l1_default
        if slice_type in (0, 1, 3) and r.u(1):             # num_ref_idx_active_override
            l0 = r.ue() + 1
            if is_b:
                l1 = r.ue() + 1
        if slice_type not in (2, 4):
            _ref_list_modification(r)
            if is_b:
                _ref_list_modification(r)
        if (pps.weighted_pred and slice_type in (0, 3)) or (pps.weighted_bipred_idc == 1 and is_b):
            _pred_weight_table(r, sps, l0, l1, is_b)
        if ref_idc:
            if idr:
                r.u(2)
            elif r.u(1):                                   # adaptive_ref_pic_marking
                while True:
                    op = r.ue()
                    if op == 0:
                        break
                    if op == 5:
                        raise NotImplementedError("memory management operation 5")
                    if op in (1, 3):
                        r.ue()
                    if op == 2:
                        r.ue()
                    if op in (3, 6):
                        r.ue()
                    if op == 4:
                        r.ue()
        if pps.cabac and slice_type not in (2, 4):
            r.ue()                                         # cabac_init_idc
        qp = pps.pic_init_qp + r.se()

        if first_mb == 0:                                  # a new picture starts
            close()
            if idr:
                idr_period += 1
                prev_msb = prev_lsb = 0
                prev_frame_num = 0
                frame_num_offset = 0
            if sps.poc_type == 0:
                max_lsb = 1 << sps.log2_max_poc_lsb
                if poc_lsb < prev_lsb and prev_lsb - poc_lsb >= max_lsb // 2:
                    msb = prev_msb + max_lsb
                elif poc_lsb > prev_lsb and poc_lsb - prev_lsb > max_lsb // 2:
                    msb = prev_msb - max_lsb
                else:
                    msb = prev_msb
                poc = msb + poc_lsb
                if ref_idc:
                    prev_msb, prev_lsb = msb, poc_lsb
            else:                                          # type 2
                if not idr and prev_frame_num > frame_num:
                    frame_num_offset += 1 << sps.log2_max_frame_num
                poc = 0 if idr else 2 * (frame_num_offset + frame_num) - (0 if ref_idc else 1)
                prev_frame_num = frame_num
            current = {"type": SLICE_TYPES[slice_type], "qps": [qp], "poc": poc,
                       "idr_period": idr_period}
        else:
            if current is None:
                raise ValueError("slice before the first picture start")
            current["qps"].append(qp)
    close()
    return sorted(pictures, key=lambda p: (p.idr_period, p.poc, p.decode_index))


def frame_qps(path: Path | str) -> list[float]:
    """Mean slice QP of each frame of an Annex B file, in display order."""
    return [p.qp for p in parse_stream(Path(path).read_bytes())]
