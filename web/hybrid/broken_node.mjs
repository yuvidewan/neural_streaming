// Pass mark 1 of "Broken streams" (docs/PLAN_hybrid.md): the player's reading and recovery code with a
// pretended decoder. node broken_node.mjs STREAM.ts FROM COUNT [OTHER.ts]; prints one JSON line.
// Pass mark 4 of "MP4 files": node broken_node.mjs A.mp4,B.mp4,... FROM COUNT
//
// The pretended picture is a fingerprint of all units (but their SEI messages) since the last keyframe, so it is right exactly
// when a real decoder's would be. A third of the cases run on a decoder that takes everything, a third
// on one that gives up (an error, later) at the first wrong picture, and a third on one that fails at
// random: it throws, reports an error later, swallows pictures, or never answers a flush. There only
// "no exception, finishes, nothing piles up, no wrong picture filtered after a loss" is checked.
import { readFileSync } from "node:fs";

globalThis.EncodedVideoChunk = class { constructor(x) { Object.assign(this, x); } };
const { reference, runMany } = await import("./broken.js");
const { Rng } = await import("./damage.js");
const { referenceMP4, runCaseMP4 } = await import("./broken_mp4.js");

const { nalUnits } = await import("./sei.js");

// the unit's bytes without SEI messages, which a decoder does not look at
const mix = (h, data) => { for (const n of nalUnits(data)) if ((n[0] & 0x1f) !== 6) h = mixAll(h, n); return h; };
const mixAll = (h, b) => { for (let i = 0; i < b.length; i++) h = Math.imul(h ^ b[i], 0x01000193); return h >>> 0; };
class Pretended {
  constructor(output, error, rng, picky) { Object.assign(this, { output, error, rng, picky }); this.state = "unconfigured"; this.decodeQueueSize = 0; this.chain = null; this.work = Promise.resolve(); }
  _bad(p) { return this.rng && this.rng.next() < p; }
  configure() { if (this._bad(0.02)) throw new Error("configure"); if (this.state === "closed") throw new Error("closed"); this.state = "configured"; this.chain = null; }
  close() { if (this.state === "closed") throw new Error("closed twice"); this.state = "closed"; }
  decode(c) {
    if (this.state !== "configured") throw new Error("not configured");
    if (this.chain === null && c.type !== "key") throw new Error("a key frame is required");
    if (this._bad(0.01)) throw new Error("decode");
    this.chain = c.type === "key" ? mix(0x811c9dc5, c.data) : mix(this.chain, c.data);
    const frame = { timestamp: c.timestamp, chain: this.chain, close() { if (this.gone) throw new Error("frame closed twice"); this.gone = true; } };
    this.decodeQueueSize++;
    this.work = this.work.then(() => {
      if (this.state !== "configured") return;
      this.decodeQueueSize--;
      if (this._bad(0.01) || (this.picky && !all.has(frame.chain))) {
        if (this.picky && frame.chain & 1) this.output(frame);   // as Chrome's hardware decoder: first a picture, then the error
        this.state = "closed"; this.error(new Error("later")); } else if (!this._bad(0.02)) this.output(frame);
    });
  }
  flush() {
    if (this._bad(0.02)) return new Promise(() => {});
    return this.work.then(() => { if (this.state !== "configured") throw new Error("aborted"); });
  }
}
const env = (rng, picky = false) => ({
  make: (output, error) => new Pretended(output, error, rng, picky), config: {}, patience: 30,
  look: async (f) => ({ chain: f.chain, crc: (u) => (ref && right.get(u.own.crc)?.has(f.chain) ? u.own.crc : ref ? -1 : u.own.crc) }),
  same: (a, b) => a.chain === b.chain,
});
const [file, from, count, otherFile] = process.argv.slice(2);
let ref = null;
const right = new Map();                                // message CRC -> the fingerprints of its picture
const all = new Set();                                  // the fingerprints of all right pictures
const load = (f) => new Uint8Array(readFileSync(f)), mp4 = /\.(mp4|mov)$/.test(file);
const got = mp4 ? await referenceMP4(file.split(",").map(load), env(null)) : await reference(load(file), env(null));
for (const p of got.pictures) all.add(p.seen.chain);
for (const p of got.pictures) if (p.unit.own) right.set(p.unit.own.crc, (right.get(p.unit.own.crc) || new Set()).add(p.seen.chain));
ref = got;
const other = otherFile ? load(otherFile) : null, run = mp4 ? runCaseMP4 : null;
if (other) for (const p of (ref = null, (await reference(other, env(null))).pictures)) all.add(p.seen.chain);
ref = got;
if (process.env.TRACE) {                                // one case of the failing kind, picture by picture
  const { runCase } = await import("./broken.js");
  for (let s = 0; s < Number(count); s++) {
    let r0 = null;
    const e = { ...env(new Rng(s)), trace: (r, x, at) => { r0 = r.pictures.map((p) => `${at(p.unit)}${p.unit.key ? "K" : ""}${p.unit.own ? "m" : ""}${p.broken ? "!" : ""}${p.filtered ? "f" : ""}${p.crcOk === null ? "" : p.crcOk ? "+" : "-"}${all.has(p.seen.chain) ? "" : "x"}`).join(" ") + JSON.stringify(r.counts); } };
    const r = await runCase(ref, Number(from), e, { strict: false, other });
    if (r.wrong.length) { console.log(s, r.wrong, r0); break; }
  }
  process.exit(0);
}
const start = Number(from), n = Math.floor(Number(count) / 3);
const exact = await runMany(ref, start, Number(count) - 2 * n, env(null), { other, run });
const picky = await runMany(ref, start + Number(count) - 2 * n, n, env(null, true), { other, run });
const failing = await runMany(ref, start + Number(count) - n, n, env(new Rng(start + 7)), { strict: false, other, run });
process.stdout.write(JSON.stringify({ exact, picky, failing, units: ref.units.length, sounds: ref.sounds, bytes: ref.bytes.length }));
