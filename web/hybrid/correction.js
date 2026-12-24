// The correction of the filter's last layer, which the sender makes from frames already sent and puts into
// the side message (docs/PLAN_more_savings.md, steps 2a and 2b): read and applied as in
// src/nvc/hybrid/correction.py (`decode`, `fold`), number by number (tests/test_hybrid_player_js.py).
// Only + - * / and floor on doubles, so every browser gets the same integers.

const FRAC = 8, M_MOST = 2 ** 14 - 1, MAX_Q = 127, TOP = 2 ** 24, WORD = 2 ** 32;
const STEPS = [82, 116, 164, 232, 328, 463, 655, 927, 1311, 1854, 2621, 3707];
const PLANES = [[0, 16], [16, 20], [20, 24]];
const CLASS = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3];
const H2 = [[1, 1], [1, -1]], H4 = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]];

// H[coefficient][output], entries -1, 0, 1: a 4x4 Hadamard transform of the luma outputs, 2x2 of U and of V
const H = (() => {
  const h = Array.from({ length: 24 }, () => new Array(24).fill(0));
  const zigzag = Array.from({ length: 16 }, (_, k) => k).sort((a, b) => (a >> 2) + (a & 3) - (b >> 2) - (b & 3) || a - b);
  zigzag.forEach((k, row) => { for (let o = 0; o < 16; o++) h[row][o] = H4[k >> 2][o >> 2] * H4[k & 3][o & 3]; });
  for (const s of [16, 20]) for (let k = 0; k < 4; k++) for (let o = 0; o < 4; o++) h[s + k][s + o] = H2[k >> 1][o >> 1] * H2[k & 1][o & 1];
  return h;
})();

class Bits {                                          // an adaptive binary range decoder
  constructor(data, at) {
    this.data = data; this.at = at; this.code = 0; this.range = WORD - 1;
    for (let i = 0; i < 4; i++) this.code = this.code * 256 + this._byte();
  }
  _byte() { return this.at < this.data.length ? this.data[this.at++] : 0; }
  bit(m) {
    const bound = m ? Math.floor(this.range / (m.a + m.b)) * m.a : Math.floor(this.range / 2);
    const bit = this.code >= bound ? 1 : 0;
    if (bit) { this.code -= bound; this.range -= bound; } else this.range = bound;
    while (this.range < TOP) { this.code = (this.code * 256 + this._byte()) % WORD; this.range *= 256; }
    if (m) {
      if (bit) m.b += 2; else m.a += 2;
      if (m.a + m.b > 4000) { m.a = (m.a >> 1) | 1; m.b = (m.b >> 1) | 1; }
    }
    return bit;
  }
}
const models = (...n) => (n.length ? Array.from({ length: n[0] }, () => models(...n.slice(1))) : { a: 1, b: 1 });

// { q: Int16Array [features + 1][24], step }. Throws if the header does not fit the filter.
export function decode(data, features) {
  if (!data.length || data[0] >> 4 >= STEPS.length || ((data[0] & 15) + 1) * 8 !== features) {
    throw new Error("damaged correction, or made for another filter");
  }
  const n = features + 1, q = new Int16Array(n * 24), bits = new Bits(data, 1);
  const some = models(4), nonzero = models(4, 4), larger = models(4, 6);
  for (const [from, to] of PLANES) {
    const seen = new Uint8Array(n);
    for (let j = from; j < to; j++) {
      const c = CLASS[j];
      if (!bits.bit(some[c])) continue;
      for (let i = 0; i < n; i++) {
        if (!bits.bit(nonzero[c][Math.min(seen[i], 3)])) continue;
        seen[i]++;
        const negative = bits.bit(null);
        let size = 1;
        while (size < MAX_Q && bits.bit(larger[c][Math.min(size - 1, 5)])) size++;
        q[i * 24 + j] = negative ? -size : size;
      }
    }
  }
  return { q, step: data[0] >> 4 };
}

// The last layer with the correction in its centre weights and biases. w: Int8Array [24][9][I], qp: Int32Array
// [M, k, C][24], as in the model file; units: whole numbers [I + 1]. Where a corrected weight leaves the
// 8-bit range, that output's weights shrink to fit and its multiplier grows by the same ratio.
export function fold(w, qp, { q, step }, units) {
  const I = units.length - 1, outW = w.slice(), outQ = qp.slice();
  let any = false;
  for (let k = 0; k < I * 24 && !any; k++) any = q[k] !== 0;
  // what the correction adds to feature i's weight (i = I: the constant's) for output o
  const d = (i, o) => {
    let s = 0;
    for (let j = 0; j < 24; j++) s += q[i * 24 + j] * H[j][o];
    return s * (STEPS[step] * units[i]) / ((o < 16 ? 4 : 2) * 2 ** (22 - FRAC));
  };
  const wo = new Float64Array(9 * I);
  for (let o = 0; o < 24; o++) {
    const C = qp[48 + o] + Math.floor(d(I, o) + 0.5);
    if (Math.abs(C) >= 2 ** 31 - 2 ** 24) throw new Error("correction too large for the integer format");
    outQ[48 + o] = C;
    let m = qp[o], k = qp[24 + o];
    if (m < 1 || !any) continue;
    const at = o * 9 * I;
    for (let x = 0; x < 9 * I; x++) wo[x] = w[at + x];
    for (let i = 0; i < I; i++) wo[4 * I + i] += d(i, o) * 2 ** k / m;
    let top = 0;
    for (let x = 0; x < 9 * I; x++) top = Math.max(top, Math.abs(wo[x]));
    if (top > 127) {
      for (let x = 0; x < 9 * I; x++) wo[x] = wo[x] * 127 / top;
      m = m * top / 127;
      while (m >= M_MOST) {
        if (k === 0) throw new Error("correction too large for the integer format");
        m /= 2; k--;
      }
    }
    for (let x = 0; x < 9 * I; x++) outW[at + x] = Math.min(127, Math.max(-127, Math.floor(wo[x] + 0.5)));
    outQ[o] = Math.floor(m + 0.5);
    outQ[24 + o] = k;
  }
  return { w: outW, qp: outQ };
}
