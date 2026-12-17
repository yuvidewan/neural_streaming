// The side message for the player (docs/PLAN_hybrid.md, amendment 1b, "Side information and the
// SEI message"): a user_data_unregistered SEI message (payload type 5) with UUID
// 32808766-4699-4a86-a347-7cb10812ce53 and 5 bytes: the model version (high 4 bits) and the level
// 0..14, or 15 for "off" (low 4 bits), then the CRC-32 of the frame's decoded Y, U and V planes.
// It comes with every IDR frame and whenever the level changes, in decode order; a frame without
// one keeps the last level. Same rules as src/nvc/hybrid/sei.py (tests/test_hybrid_player_js.py
// checks the two agree and fuzzes this parser: it must never throw on any input).

export const UUID = Uint8Array.from([0x32, 0x80, 0x87, 0x66, 0x46, 0x99, 0x4a, 0x86,
                                     0xa3, 0x47, 0x7c, 0xb1, 0x08, 0x12, 0xce, 0x53]);
export const OFF = 15;

// NAL units of an Annex B byte string (start codes and trailing zero bytes removed)
export function nalUnits(bytes) {
  const starts = [];
  for (let i = 0; i + 2 < bytes.length; i++) {
    if (bytes[i] === 0 && bytes[i + 1] === 0 && bytes[i + 2] === 1) { starts.push(i + 3); i += 2; }
  }
  const out = [];
  for (let k = 0; k < starts.length; k++) {
    const s = starts[k];
    let end = k + 1 < starts.length ? starts[k + 1] - 3 : bytes.length;
    while (end > s && bytes[end - 1] === 0) end--;
    if (end > s) out.push(bytes.subarray(s, end));
  }
  return out;
}

function unescapeRbsp(nal) {
  const out = new Uint8Array(nal.length);
  let n = 0, zeros = 0;
  for (let i = 0; i < nal.length; i++) {
    const b = nal[i];
    if (zeros >= 2 && b === 3) { zeros = 0; continue; }
    out[n++] = b;
    zeros = b === 0 ? zeros + 1 : 0;
  }
  return out.subarray(0, n);
}

// Our message from one SEI NAL unit (header byte included), or null. Walks the SEI messages with
// bounds checks and skips the others.
export function parseSei(nal) {
  if (!nal || nal.length < 1 || (nal[0] & 0x1f) !== 6) return null;
  const d = unescapeRbsp(nal.subarray(1));
  let i = 0;
  while (i < d.length && d[i] !== 0x80) {
    let type = 0;
    while (i < d.length && d[i] === 0xff) { type += 255; i++; }
    if (i >= d.length) return null;
    type += d[i++];
    let size = 0;
    while (i < d.length && d[i] === 0xff) { size += 255; i++; }
    if (i >= d.length) return null;
    size += d[i++];
    if (i + size > d.length) return null;
    if (type === 5 && size === 21) {
      let same = true;
      for (let k = 0; k < 16; k++) if (d[i + k] !== UUID[k]) { same = false; break; }
      if (same) {
        const b = d[i + 16];
        const crc = ((d[i + 17] << 24) | (d[i + 18] << 16) | (d[i + 19] << 8) | d[i + 20]) >>> 0;
        return { version: b >> 4, level: b & 15, crc };
      }
    }
    i += size;
  }
  return null;
}

// The message in an access unit (Annex B bytes), or null
export function readSide(au) {
  for (const nal of nalUnits(au)) {
    if ((nal[0] & 0x1f) === 6) {
      const side = parseSei(nal);
      if (side) return side;
    }
  }
  return null;
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

// CRC-32 (zlib's) of a sequence of byte ranges, continuing from `crc`
export function crc32Update(crc, bytes, start = 0, end = bytes.length) {
  let c = ~crc >>> 0;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return ~c >>> 0;
}

// CRC-32 of a decoded frame's tight Y, U and V planes, read from a VideoFrame copy with its
// layout {nv12, ystride, cstride, coff, voff} (as the bench page builds it)
export function frameCrc(buf, layout, w, h) {
  let crc = 0;
  for (let y = 0; y < h; y++) crc = crc32Update(crc, buf, y * layout.ystride, y * layout.ystride + w);
  const cw = w / 2, ch = h / 2;
  if (layout.nv12) {
    const row = new Uint8Array(cw);
    for (const plane of [0, 1]) {
      for (let y = 0; y < ch; y++) {
        const base = layout.coff + y * layout.cstride + plane;
        for (let x = 0; x < cw; x++) row[x] = buf[base + 2 * x];
        crc = crc32Update(crc, row);
      }
    }
  } else {
    for (const off of [layout.coff, layout.voff]) {
      for (let y = 0; y < ch; y++) crc = crc32Update(crc, buf, off + y * layout.cstride, off + y * layout.cstride + cw);
    }
  }
  return crc;
}

// The level each access unit gets, in decode order: the last message's (null before the first)
export class LevelTracker {
  constructor() { this.side = null; }
  next(side) { if (side) this.side = side; return this.side; }
}
