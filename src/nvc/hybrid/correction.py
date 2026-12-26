"""The sender's correction of the filter's last layer (docs/PLAN_more_savings.md, step 2).

The filter ends in a 3x3 convolution from its feature channels (integers 0..127) to 24 output
planes (a 4x4 block of luma, a 2x2 block of U and of V). The sender has the original video. From
frames it has already sent it solves a least-squares problem: which small change of the last
layer's centre weights and biases brings the filtered frames closest to the original? The change
is quantised, coded and sent; the player adds it to its 8-bit weights once and then does the
same work per pixel as before.

- `Stats`: the normal equations, summed over past frames with a half-life.
- `solve`: the quantised correction, by coordinate descent on (error in bits) + (coded bits).
- `encode`, `decode`: an adaptive binary range coder; `decode` never raises on damaged bytes
  other than `ValueError`, and always ends.
- `SenderRules`: every choice a sender makes with corrections, for the scorer and the live
  sender alike: when to send one, when to send it again, which level, what message.
- `fold`: the corrected last layer (int8 weights, 14-bit multipliers), the same on every machine:
  only + - * / and floor on IEEE doubles, which Python, numpy and JavaScript round alike.

The correction, in output steps (0..255) per feature step, is
  D[i][o] = sum_j q[i][j] H[j][o] * STEPS[s] * unit[i] / (sqrt(n) * 2^22)
with q small integers, H a Hadamard matrix over the n = 16 (luma) or 4 (U, V) outputs of a
plane, and unit[i] about 1024 / (typical size of feature i), fixed per filter version.
"""

from __future__ import annotations

import zlib
from typing import Any, Callable

import numpy as np

from nvc.hybrid import sender
from nvc.hybrid.intfilter import FRAC, M_BITS
from nvc.hybrid.sei import LATER, MAX_CORRECTION, OFF, START, UUID, _escape

PLANES = (slice(0, 16), slice(16, 20), slice(20, 24))     # luma, U, V outputs
WEIGHTS = (6 / 8, 1 / 8, 1 / 8)                           # PSNR_YUV
STEPS = tuple(int(round(4096 * 0.02 * 2 ** (s / 2))) for s in range(12))   # 0.02 to 0.9 steps
UNIT_ONE = 1024
MAX_Q = 127


def _hadamard(n: int) -> np.ndarray:
    h = np.array([[1]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    order = np.argsort([(np.diff(r) != 0).sum() for r in h], kind="stable")   # few sign changes first
    return h[order]


def _transform() -> tuple[np.ndarray, np.ndarray]:
    """(H [24, 24] with entries -1, 0, 1, rows = coefficients, columns = outputs; sqrt(n) [24])."""
    h4, h2 = _hadamard(4), _hadamard(2)
    h = np.zeros((24, 24), dtype=np.int64)
    luma = np.kron(h4, h4)
    zigzag = sorted(range(16), key=lambda k: (k // 4 + k % 4, k))
    h[:16, :16] = luma[zigzag]
    for s in PLANES[1:]:
        h[s, s] = np.kron(h2, h2)
    return h, np.array([4] * 16 + [2] * 8, dtype=np.int64)


H, ROOT = _transform()
T = H / ROOT[:, None]                                       # orthonormal


# --------------------------------------------------------------------------------------------
# the sender: normal equations and the solver
# --------------------------------------------------------------------------------------------


class Stats:
    """Sums over frames of a a^T, a r^T, r^2 (a: the features and a constant 1; r: what the
    filter still misses, original minus filtered, per output). Older frames fade with
    `half_life` frames."""

    def __init__(self, features: int, half_life: float) -> None:
        self.fade = 0.5 ** (1.0 / half_life)
        self.size = features + 1
        self.clear()

    def clear(self) -> None:
        self.g = np.zeros((self.size, self.size))
        self.b = np.zeros((self.size, 24))
        self.e = np.zeros(24)
        self.n = 0.0
        self.frames = 0

    def add(self, g: np.ndarray, b: np.ndarray, e: np.ndarray, n: int) -> None:
        for old, new in ((self.g, g), (self.b, b), (self.e, e)):
            old *= self.fade
            old += new
        self.n = self.n * self.fade + n
        self.frames += 1


def matrix(q: np.ndarray, step: int, units: np.ndarray) -> np.ndarray:
    """The correction D [features + 1, 24] in output steps, as floats (for the sender's sums)."""
    return (q @ H) * (STEPS[step] * np.asarray(units, dtype=np.float64)[:, None]) / (ROOT * 2.0 ** 22)


def saved_error(st: Stats, d: np.ndarray) -> np.ndarray:
    """How much squared error the correction `d` removes from each output, on the summed frames."""
    return 2 * (d * st.b).sum(0) - np.einsum("io,ij,jo->o", d, st.g, d)


def gain_db(st: Stats, d: np.ndarray) -> float:
    """PSNR_YUV gain of `d` on the summed frames; 1/12 is the error of rounding to 8 bits."""
    saved, out = saved_error(st, d), 0.0
    for w, s in zip(WEIGHTS, PLANES):
        floor = st.n * (s.stop - s.start) / 12
        before = st.e[s].sum() + floor
        out += w * 10 * np.log10(before / max(before - saved[s].sum(), floor * 0.5 + 1e-9))
    return float(out)


CLASS = np.array([0] + [1] * 15 + [2, 3, 3, 3] * 2)          # luma mean, luma detail, chroma mean, detail


def solve(st: Stats, units: np.ndarray, bits_per_db: float, sweeps: int = 4,
          steps: tuple[int, ...] = (2, 4, 6, 8)) -> tuple[np.ndarray, int, bytes] | None:
    """The correction with the best (bits saved - bits spent) on the summed frames, or None.
    `bits_per_db`: what one dB on the coming frames is worth, in bits."""
    best = None
    g = st.g + np.diag(1e-4 * np.diag(st.g) + 1e-6)
    diag = np.diag(g)
    bt = st.b @ T.T
    price = np.zeros(24)                                       # bits per unit of squared error
    for w, s in zip(WEIGHTS, PLANES):
        price[s] = bits_per_db * w * 10 / np.log(10) / (st.e[s].sum() + st.n * (s.stop - s.start) / 12 + 1e-9)
    order = np.argsort(-np.abs(bt / np.sqrt(diag)[:, None]).max(1))
    for step in steps:
        size = STEPS[step] * np.asarray(units, dtype=np.float64) / 2.0 ** 22     # one step of row i
        q = np.zeros((st.size, 24))
        zero, some = np.full(4, 0.2), np.full(4, 3.0)          # bits of a zero, of a non-zero, by class
        gw = np.zeros((st.size, 24))                           # g @ (q * size)
        for sweep in range(sweeps):
            for i in order:
                old = q[i]
                target = (bt[i] - gw[i] + diag[i] * old * size[i]) / (diag[i] * size[i])
                near = np.clip(np.round(target), -MAX_Q, MAX_Q)
                less = near - np.sign(near)
                curve = price * diag[i] * size[i] ** 2
                cost = []
                for c in (np.zeros(24), less, near):
                    bits = np.where(c == 0, zero[CLASS], some[CLASS] + 2 * np.log2(np.maximum(np.abs(c), 1)))
                    cost.append(curve * (target - c) ** 2 + bits)
                new = np.choose(np.argmin(cost, 0), [np.zeros(24), less, near])
                if (new != old).any():
                    gw += np.outer(g[:, i], (new - old) * size[i])
                    q[i] = new
            for c in range(4):
                p = np.clip((q[:, CLASS == c] != 0).mean(), 0.004, 0.996)
                zero[c], some[c] = -np.log2(1 - p), 2 - np.log2(p)
        qi = q.astype(np.int64)
        if not qi.any():
            continue
        data = encode(qi, step)
        value = gain_db(st, matrix(qi, step, units)) * bits_per_db - 8 * len(data)
        if best is None or value > best[0]:
            best = (value, qi, step, data)
    return None if best is None or best[0] <= 0 else best[1:]


# --------------------------------------------------------------------------------------------
# coding: 1 byte (step, number of features / 8), then an adaptive binary range coder
# --------------------------------------------------------------------------------------------

TOP = 1 << 24


class _Bit:
    """An adaptive bit: counts of zeros and ones."""

    __slots__ = ("a", "b")

    def __init__(self) -> None:
        self.a = self.b = 1

    def saw(self, bit: int) -> None:
        if bit:
            self.b += 2
        else:
            self.a += 2
        if self.a + self.b > 4000:
            self.a, self.b = (self.a >> 1) | 1, (self.b >> 1) | 1


class _Encoder:
    def __init__(self) -> None:
        self.low, self.range, self.out = 0, 0xFFFFFFFF, bytearray()

    def bit(self, m: _Bit | None, bit: int) -> int:
        total, zero = (2, 1) if m is None else (m.a + m.b, m.a)
        bound = self.range // total * zero
        if bit:
            self.low += bound
            self.range -= bound
        else:
            self.range = bound
        self._carry()
        while self.range < TOP:
            self.out.append(self.low >> 24)
            self.low = (self.low << 8) & 0xFFFFFFFF
            self.range <<= 8
        if m is not None:
            m.saw(bit)
        return bit

    def _carry(self) -> None:
        if self.low >> 32:                                   # into the bytes already written
            self.low &= 0xFFFFFFFF
            i = len(self.out) - 1
            while self.out[i] == 255:
                self.out[i] = 0
                i -= 1
            self.out[i] += 1

    def done(self) -> bytes:
        for k in range(32, -1, -1):                          # the shortest number inside the last range
            v = (self.low + self.range - 1) >> k << k
            if v >= self.low:
                break
        self.low = v
        self._carry()
        for _ in range(4):
            self.out.append(self.low >> 24)
            self.low = (self.low << 8) & 0xFFFFFFFF
        while self.out and self.out[-1] == 0:                # the decoder reads zeros past the end
            self.out.pop()
        return bytes(self.out)


class _Decoder:
    def __init__(self, data: bytes) -> None:
        self.data, self.at, self.code, self.range = data, 0, 0, 0xFFFFFFFF
        for _ in range(4):
            self.code = self.code << 8 | self._byte()

    def _byte(self) -> int:
        self.at += 1
        return self.data[self.at - 1] if self.at <= len(self.data) else 0

    def bit(self, m: _Bit | None, _bit: int = 0) -> int:
        total, zero = (2, 1) if m is None else (m.a + m.b, m.a)
        bound = self.range // total * zero
        bit = int(self.code >= bound)
        if bit:
            self.code -= bound
            self.range -= bound
        else:
            self.range = bound
        while self.range < TOP:
            self.code = (self.code << 8 | self._byte()) & 0xFFFFFFFF
            self.range = self.range << 8
        if m is not None:
            m.saw(bit)
        return bit


def _walk(coder, q: np.ndarray) -> None:
    """The one description of the coded order, for both directions: the encoder reads `q`, the
    decoder fills it. Per output coefficient j: a "row has anything" bit, then per feature i: zero
    or not (context: how many of the feature's earlier coefficients in this plane are non-zero),
    sign, size."""
    writing = isinstance(coder, _Encoder)
    n = q.shape[0]
    some = [_Bit() for _ in range(4)]
    nonzero = [[_Bit() for _ in range(4)] for _ in range(4)]
    larger = [[_Bit() for _ in range(6)] for _ in range(4)]
    for s in PLANES:
        seen = [0] * n
        for j in range(s.start, s.stop):
            c = int(CLASS[j])
            if not coder.bit(some[c], int(writing and bool(q[:, j].any()))):
                continue
            for i in range(n):
                v = int(q[i, j]) if writing else 0
                if not coder.bit(nonzero[c][min(seen[i], 3)], int(v != 0)):
                    continue
                seen[i] += 1
                negative = coder.bit(None, int(v < 0))
                size = 1
                while size < MAX_Q and coder.bit(larger[c][min(size - 1, 5)], int(abs(v) > size)):
                    size += 1
                if not writing:
                    q[i, j] = -size if negative else size


def encode(q: np.ndarray, step: int) -> bytes:
    n = q.shape[0]
    if q.shape[1] != 24 or (n - 1) % 8 or not 8 <= n - 1 <= 128 or not 0 <= step < len(STEPS) \
            or np.abs(q).max() > MAX_Q:
        raise ValueError("not a correction this format can hold")
    coder = _Encoder()
    _walk(coder, q)
    data = bytes([step << 4 | ((n - 1) // 8 - 1)]) + coder.done()
    if len(data) > MAX_CORRECTION:
        raise ValueError("not a correction this format can hold")
    return data


def decode(data: bytes, features: int) -> tuple[np.ndarray, int]:
    """(q, step). Raises ValueError if the header does not fit the filter; other damage gives
    some correction, so the message carries a checksum."""
    if not data or data[0] >> 4 >= len(STEPS) or ((data[0] & 15) + 1) * 8 != features:
        raise ValueError("damaged correction, or made for another filter")
    q = np.zeros((features + 1, 24), dtype=np.int64)
    _walk(_Decoder(data[1:]), q)
    return q, data[0] >> 4


# --------------------------------------------------------------------------------------------
# the player: the corrected last layer
# --------------------------------------------------------------------------------------------


def tail_tables(meta: dict, blob: bytes) -> dict[str, np.ndarray]:
    """The last layer as `fold` takes it, from the player's files."""
    L = meta["layers"][-1]
    w = np.frombuffer(blob, np.int8, 4 * L["w_words"], L["w_offset"]).reshape(24, 9, -1)
    qp = np.frombuffer(blob, np.int32, L["q_words"], L["q_offset"]).reshape(3, 24)
    return {"w": w.transpose(0, 2, 1).reshape(24, -1, 3, 3), "M": qp[0], "k": qp[1], "C": qp[2]}


def fold(tail: dict[str, Any], q: np.ndarray, step: int, units: np.ndarray) -> dict[str, Any]:
    """The last layer with the correction in its centre weights and biases, in the same format:
    w int8 [24, I, 3, 3], M below 2^14, k in 0..31, C. Where a corrected weight leaves the 8-bit
    range, that output's weights shrink to fit and its multiplier grows by the same ratio."""
    w = np.asarray(tail["w"], dtype=np.float64)
    m, k = np.asarray(tail["M"], dtype=np.float64), np.asarray(tail["k"], dtype=np.int64)
    scale = STEPS[step] * np.asarray(units, dtype=np.float64)                 # whole numbers
    d = (q @ H).astype(np.float64) * scale[:, None] / (ROOT * 2.0 ** (22 - FRAC))   # [I + 1, 24]
    out_w, out_m, out_k = np.asarray(tail["w"]).copy(), m.copy(), k.copy()
    for o in range(24):
        if m[o] < 1 or not q[:-1].any():
            continue
        wo = w[o].copy()
        wo[:, 1, 1] += d[:-1, o] * 2.0 ** int(k[o]) / m[o]
        top = float(np.abs(wo).max())
        mm, kk = float(m[o]), int(k[o])
        if top > 127:
            wo = wo * 127 / top
            mm = mm * top / 127
            while mm >= 2 ** M_BITS - 1:
                if kk == 0:
                    raise ValueError("correction too large for the integer format")
                mm, kk = mm / 2, kk - 1
        out_w[o] = np.clip(np.floor(wo + 0.5), -127, 127).astype(np.int8)
        out_m[o], out_k[o] = np.floor(mm + 0.5), kk
    c = np.asarray(tail["C"], dtype=np.float64) + np.floor(d[-1] + 0.5)
    if np.abs(c).max() >= 2.0 ** 31 - 2.0 ** 24:
        raise ValueError("correction too large for the integer format")
    return {"w": out_w, "M": out_m.astype(np.int32), "k": out_k.astype(np.int32), "C": c.astype(np.int32)}


def units_from_rms(rms: np.ndarray) -> np.ndarray:
    """Whole-number units for the features and the constant, from the features' typical size."""
    rms = np.append(np.asarray(rms, dtype=np.float64), 1.0)
    return np.clip(np.round(UNIT_ONE / np.maximum(rms, 1e-3)), 4, 8 * UNIT_ONE).astype(np.int64)


# --------------------------------------------------------------------------------------------
# the message, and the live sender's use of corrections
# --------------------------------------------------------------------------------------------


def message(version: int, level: int, crc: int, ident: int, data: bytes = b"") -> bytes:
    """The side message with corrections: the level message of `sei.sei_nal` with one more byte,
    the number of the correction this frame uses (0: none; + LATER: it only comes along), the
    CRC-32 of everything behind the UUID, and the correction's bytes when one comes with it.
    Players that know only the 21-byte message skip it."""
    head = bytes([(version & 15) << 4 | (level & 15)]) + (crc & 0xFFFFFFFF).to_bytes(4, "big") + bytes([ident & 255])
    payload = UUID + head + zlib.crc32(data, zlib.crc32(head)).to_bytes(4, "big") + data
    size = bytes([255] * (len(payload) // 255) + [len(payload) % 255])
    return START + b"\x06" + _escape(b"\x05" + size + payload + b"\x80")


CORRECTED = 16                 # state = level, + 16 when the correction is used (OFF stays 15)


class LiveCorrection:
    """When to make and send a correction, looking only at frames already sent.

    - A new one is tried when at least 4 frames are summed, a second has passed since the last
      one, and then every quarter of a second.
    - It is sent only if, on the summed frames, it saves more than it costs over the next second
      (with a fifth taken off, because it was made from those frames), and if it helps the frame
      it would be sent with.
    - After a scene cut the sums start again and the one-second wait is dropped. A cut: the picture
      differs from the one before (in decode order) by 25 levels or more on average, and by three
      times as much as lately (fast motion alone reaches 39)."""

    MIN_FRAMES, MARGIN, CUT, CUT_RATIO = 4, 0.8, 25.0, 3.0

    def __init__(self, units: np.ndarray, fps: float) -> None:
        self.units, self.fps = np.asarray(units), float(fps)
        self.stats = Stats(len(units) - 1, half_life=fps)
        self.current: np.ndarray | None = None               # D of the correction in force
        self.ident = 0
        self.wait = 0                                        # frames until the next attempt
        self.moved: list[float] = []                         # the last mean differences between frames

    def picture_moved(self, difference: float) -> bool:
        """Told before each frame: its mean absolute luma difference from the one before."""
        usual = sum(self.moved) / len(self.moved) if self.moved else 0.0
        cut = difference >= self.CUT and difference >= self.CUT_RATIO * usual
        self.moved = [] if cut else [*self.moved[-7:], float(difference)]
        if cut:
            self.scene_cut()
        return cut

    def scene_cut(self) -> None:
        self.stats.clear()
        self.wait = 0

    def propose(self, mean_bytes: float) -> tuple[bytes, np.ndarray, int] | None:
        """Before a frame is sent: (coded bytes, q, step) of a correction worth sending, or None."""
        self.wait -= 1
        if self.wait >= 0 or self.stats.frames < self.MIN_FRAMES:
            return None
        self.wait = max(int(round(self.fps / 4)), 1)
        bits_per_db = sender.DB_IS_WORTH * 8 * mean_bytes * self.fps
        found = solve(self.stats, self.units, bits_per_db)
        if found is None:
            return None
        q, step, data = found
        now = 0.0 if self.current is None else max(gain_db(self.stats, self.current), 0.0)
        gain = gain_db(self.stats, matrix(q, step, self.units)) - now
        return (data, q, step) if self.MARGIN * gain * bits_per_db > 8 * (len(data) + 6) else None

    def sent(self, q: np.ndarray, step: int) -> int:
        self.current = matrix(q, step, self.units)
        self.ident = self.ident % (LATER - 1) + 1
        self.wait = int(round(self.fps))
        return self.ident

    def worth_repeating(self, mean_bytes: float, frames: float, size: int) -> bool:
        """Whether the correction in force is worth its bytes once more, for the next `frames` frames."""
        if self.current is None or not self.stats.frames:
            return False
        bits_per_db = sender.DB_IS_WORTH * 8 * mean_bytes * min(frames, self.fps)
        return self.MARGIN * gain_db(self.stats, self.current) * bits_per_db > 8 * (size + 5)

    def dropped(self) -> None:
        self.current = None


class SenderRules:
    """A sender's choices, frame by frame in decode order (docs/PLAN_more_savings.md, steps 1, 2a
    and 2b). For each frame:

    1. `moved` with the mean luma difference from the frame before (not for the first frame);
    2. `levels`: the levels to filter at (at most 4), and `propose`: a new correction or None;
    3. the caller scores the levels without a correction ("off" included), with the one in force
       (if `held`) and with the new one (6*PSNR_Y + PSNR_U + PSNR_V each);
    4. `decide`: the state (level, + CORRECTED if a correction is used) and the message, if due
       (only then `crc`, the CRC-32 of the decoded picture, is asked for);
    5. `add`: the sums of this frame's best level without a correction, for later corrections.

    `repeat`: the correction in force comes again with keyframes, or is dropped there (step 2b).
    Without it, it stays (as step 2a was measured)."""

    def __init__(self, version: int, units: np.ndarray, fps: float, repeat: bool = True) -> None:
        self.version, self.repeat = version, repeat
        self.level, self.live = sender.StickyLevel(), LiveCorrection(units, fps)
        self.held: tuple[bytes, np.ndarray, int] | None = None
        self.new: tuple[bytes, np.ndarray, int] | None = None
        self.new_taken = False                               # by the last `decide`
        self.sent_bytes: list[int] = []                      # of each correction sent, the repeated ones too

    def moved(self, difference: float) -> None:
        self.live.picture_moved(difference)

    def levels(self, tried: list[int]) -> list[int]:
        last = self.level.last
        return sorted({*tried, *([] if last in (None, OFF) else [last & 15])})

    def propose(self) -> tuple[bytes, np.ndarray, int] | None:
        self.new = self.live.propose(self.level.mean_bytes())
        return self.new

    def decide(self, key: bool, crc: Callable[[], int], frame_bytes: int, plain: dict[int, float],
               held: dict[int, float], new: dict[int, float]) -> tuple[int, bytes | None]:
        data, ident, extra = b"", self.live.ident, held if self.held else {}
        self.new_taken = bool(self.new and new) and max(new.values()) > max([*plain.values(), *extra.values()])
        if self.new_taken:
            self.held, data, extra = self.new, self.new[0], new
            ident = self.live.sent(*self.new[1:])
        with_it = {lv + CORRECTED: x for lv, x in extra.items()}
        if key and self.repeat and self.held and not self.new_taken:
            if self.live.worth_repeating(self.level.mean_bytes(), self.level.period, len(self.held[0])):
                data = self.held[0]
            else:
                self.held, with_it = None, {}
                self.live.dropped()
        before = self.level.last
        state = self.level.choose({**plain, **with_it}, key or bool(data), frame_bytes, key=key)
        if data:
            self.sent_bytes.append(len(data))
        if not (key or data or state != before):
            return state, None
        number = ident if state & CORRECTED else ident + LATER if data else 0
        return state, message(self.version, state & 15, crc(), number, data)

    def add(self, g: np.ndarray, b: np.ndarray, e: np.ndarray, n: int) -> None:
        self.live.stats.add(g, b, e, n)
