// Damages an MPEG-TS stream on purpose, repeatably from a seed (docs/PLAN_hybrid.md, "Broken
// streams"). Used under Node (tests, scripts/hybrid_broken.py) and in the browser (broken.html).

const P = 188;

export class Rng {                                    // mulberry32
  constructor(seed) { this.s = seed >>> 0; }
  next() {
    this.s = (this.s + 0x6d2b79f5) >>> 0;
    let t = this.s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  below(n) { return Math.floor(this.next() * n); }
  bytes(n) { return Uint8Array.from({ length: n }, () => this.below(256)); }
}

export function join(parts) {
  const out = new Uint8Array(parts.reduce((n, x) => n + x.length, 0));
  let o = 0;
  for (const x of parts) { out.set(x, o); o += x.length; }
  return out;
}

export const pidOf = (b, i) => ((b[i + 1] & 0x1f) << 8) | b[i + 2];

// where the PES header of the packet at `i` starts, if one starts there (-1: none)
function pesAt(b, i) {
  if (!(b[i + 1] & 0x40) || !(b[i + 3] & 0x10)) return -1;
  const p = i + 4 + (b[i + 3] & 0x20 ? 1 + b[i + 4] : 0);
  return p + 14 <= i + P && b[p] === 0 && b[p + 1] === 0 && b[p + 2] === 1 && b[p + 7] & 0x80 ? p : -1;
}
function readTime(b, i) {
  return (((b[i] >> 1) & 7) * 1073741824) + (b[i + 1] * 4194304) + ((b[i + 2] >> 1) << 15) + (b[i + 3] << 7) + (b[i + 4] >> 1);
}
function writeTime(b, i, t) {
  const v = ((t % 2 ** 33) + 2 ** 33) % 2 ** 33;
  b[i] = (b[i] & 0xf1) | (Math.floor(v / 1073741824) << 1);
  b[i + 1] = Math.floor(v / 4194304) & 0xff;
  b[i + 2] = ((v >>> 0) >>> 14 & 0xfe) | 1;
  b[i + 3] = (v >>> 0) >>> 7 & 0xff;
  b[i + 4] = ((v >>> 0) << 1 & 0xfe) | 1;
}
// moves the timestamps (PTS, and DTS if there is one) of every PES that starts in b by f(old)
export function moveTimes(b, f) {
  for (let i = 0; i + P <= b.length; i += P) {
    const p = pesAt(b, i);
    if (p < 0) continue;
    const by = f(readTime(b, p + 9));
    writeTime(b, p + 9, readTime(b, p + 9) + by);
    if (b[p + 7] & 0x40 && p + 19 <= i + P) writeTime(b, p + 14, readTime(b, p + 14) + by);
  }
}

// kind -> (the packets of the damaged stretch, rng, the whole stream) => what comes instead.
// `lost` marks the kinds a player can notice for certain: packets are gone.
export const KINDS = {
  one_packet_lost: { lost: true, f: (b, r) => { const i = P * r.below(b.length / P); return join([b.subarray(0, i), b.subarray(i + P)]); } },
  packets_lost: { lost: true, f: (b, r) => {
    const keep = [];
    for (let i = 0; i < b.length; i += P) if (r.next() > 0.15) keep.push(b.subarray(i, i + P));
    return join(keep);
  } },
  all_lost: { lost: true, f: () => new Uint8Array(0) },
  bits: { f: (b, r) => { const o = b.slice(); for (let k = 0; k < 1 + b.length / 2000; k++) o[r.below(o.length)] ^= 1 << r.below(8); return o; } },
  overwritten: { f: (b, r) => { const o = b.slice(); for (let k = 0; k < 4; k++) o.set(r.bytes(Math.min(400, o.length)), r.below(Math.max(1, o.length - 400))); return o; } },
  junk: { f: (b, r) => { const i = r.below(b.length); return join([b.subarray(0, i), r.bytes(1 + r.below(2000)), b.subarray(i)]); } },
  bytes_missing: { f: (b, r) => { const i = r.below(b.length); return join([b.subarray(0, i), b.subarray(Math.min(b.length, i + 1 + r.below(900)))]); } },
  repeated: { f: (b, r) => { const i = P * r.below(b.length / P), e = Math.min(b.length, i + P * (1 + r.below(40))); return join([b.subarray(0, e), b.subarray(i, e), b.subarray(e)]); } },
  swapped: { f: (b, r) => {
    const o = b.slice(), n = b.length / P;
    for (let k = 0; k < 6; k++) { const i = P * r.below(n), j = P * r.below(n), t = o.slice(i, i + P); o.copyWithin(i, j, j + P); o.set(t, j); }
    return o;
  } },
  times: { f: (b, r) => { const o = b.slice(); moveTimes(o, () => (r.next() < 0.4 ? Math.floor((r.next() - 0.5) * 2 ** 33) : r.next() < 0.3 ? r.below(400000) - 200000 : 0)); return o; } },
  tables: { f: (b, r, all) => {                       // damaged, and false tables that name other streams
    const o = b.slice(), extra = [];
    const pmt = all.length > P ? pidOf(all, P * [0, 1, 2].findIndex((k) => pidOf(all, P * k) === 0) + P) : 256;
    for (let i = 0; i < o.length; i += P) if (pidOf(o, i) === 0 || pidOf(o, i) === pmt) for (let k = 0; k < 3; k++) o[i + 5 + r.below(30)] = r.below(256);
    for (let k = 0; k < 5; k++) { const t = all.slice(k & 1 ? 0 : P, k & 1 ? P : 2 * P); for (let m = 0; m < 4; m++) t[8 + r.below(24)] = r.below(256); extra.push(t); }
    return join([...extra, o]);
  } },
  sound: { f: (b, r) => {                             // false AAC headers in the sound's packets
    const o = b.slice();
    for (let i = 0; i < o.length; i += P) {
      if (pidOf(o, i) !== 0x101 && pidOf(o, i) !== 0x200) continue;
      const j = i + 20 + r.below(120);
      o.set([0xff, 0xf1, r.below(256), r.below(256), r.below(256), r.below(256), 0xfc], j);
    }
    return o;
  } },
};

// Damage that hits only our side messages (docs/PLAN_more_savings.md, step 2b), inside MPEG-TS packets whose
// headers stay whole, so nothing else shows it. Found by the first 8 bytes of the UUID (sei.js).
const MARK = [0x32, 0x80, 0x87, 0x66, 0x46, 0x99, 0x4a, 0x86];
KINDS.messages = { f: (b, r) => {
  const o = b.slice(), at = [];
  for (let i = 0; i + 8 <= b.length; i++) if (b[i] === MARK[0] && MARK.every((v, k) => b[i + k] === v)) at.push(i);
  // the k-th byte from a message's UUID on (before it: negative), over the headers of its packets
  const place = (i, k) => {
    const start = P * Math.floor(i / P);
    if (k < 0 || i + k < start + P) return Math.max(start + 4, i + k);
    let left = i + k - start - P;
    for (let p = start + P; p < b.length; p += P) {
      if (pidOf(b, p) !== pidOf(b, start) || (b[p + 1] & 0x40)) continue;       // another stream's, or a new picture's
      const head = p + 4 + (b[p + 3] & 0x20 ? 1 + b[p + 4] : 0);
      if (head + left < p + P) return head + left;
      left -= p + P - head;
    }
    return start + P - 1;
  };
  for (const i of at) {
    if (r.next() < 0.4) continue;
    const kind = r.below(6), k = r.below(3) ? r.below(26) : r.below(420) - 8;    // the UUID and the numbers, or the rest, too
    if (kind < 2) for (let n = 0; n <= r.below(3); n++) o[place(i, k + r.below(4))] ^= 1 << r.below(8);
    else if (kind === 2) for (let n = 0; n < 1 + r.below(8); n++) o[place(i, k + n)] = r.below(256);
    else if (kind === 3) o[place(i, 21)] = r.below(256);                         // the correction's number
    else if (kind === 4) o[place(i, 16)] = r.below(256);                         // the version and the level
    else {                                                                      // another message's numbers
      const j = at[r.below(at.length)];
      for (let n = 16; n < 26; n++) o[place(i, n)] = b[place(j, n)];
    }
  }
  return o;
} };

// `bytes` with packets [from, to) replaced as `kind` says. `until`: where undamaged data goes on.
export function damage(bytes, kind, rng, from, to) {
  const a = from * P, b = Math.min(to * P, bytes.length);
  const middle = KINDS[kind].f(bytes.slice(a, b), rng, bytes);
  return { bytes: join([bytes.subarray(0, a), middle, bytes.subarray(b)]), until: a + middle.length };
}

// The sender's clock changes by `by` ticks at packet `from` (it was started again)
export function jump(bytes, from, by) {
  const o = bytes.slice();
  moveTimes(o.subarray(from * P), () => by);
  return o;
}
