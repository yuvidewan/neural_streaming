// Damaged MP4 files through the player's own loader and recovery code (docs/PLAN_hybrid.md, "MP4 files",
// pass mark 4), under Node (broken_node.mjs) or with the browser's decoder (broken.html). Every case can
// be repeated from its number.

import { Intake, Trust } from "./intake.js";
import { loadStream } from "./source.js";
import { OFF } from "./sei.js";
import { Rng, join } from "./damage.js";
import { fnv } from "./broken.js";

const PAUSE = 900000;                                 // 10 s
const MESSAGE = /^(there is no |this MP4 file |this file is empty|the (video|index) (in|of) this )/;

// the file as the player plays it: every picture once, in the order the decoder gives them
async function play(src, env) {
  const out = [], trust = new Trust();
  let wake = null;
  const notify = () => { if (wake) { const w = wake; wake = null; w(); } };
  const intake = new Intake(env.make, env.config, { onPicture: notify, patience: env.patience });
  const take = async () => {
    for (let p = intake.next(); p; p = intake.next()) {
      const seen = await env.look(p.frame);
      p.frame.close();
      const crcOk = p.unit.own ? seen.crc(p.unit) === p.unit.own.crc : null;
      const on = trust.picture(p.unit.key, p.broken, crcOk, true);
      out.push({ unit: p.unit, seen, crcOk, broken: p.broken, filtered: on && !!p.unit.tracked && p.unit.tracked.level !== OFF });
    }
  };
  for (const u of src.units) {
    while (!intake.room()) {
      if (!intake.pictures.length) {
        let timer = null;
        await new Promise((r) => { wake = r; timer = setTimeout(notify, 50); });
        clearTimeout(timer);
      }
      await take();
      intake.check();
    }
    intake.feed({ ...u });
  }
  await intake.finish();
  await take();
  intake.close();
  return { pictures: out, counts: intake.counts };
}

export async function referenceMP4(files, env) {
  const refs = [];
  for (const bytes of files) {
    const src = loadStream(bytes), r = await play(src, env);
    const index = new Map(src.units.map((u, i) => [fnv(u.data), i]));
    if (index.size !== src.units.length || r.pictures.length !== src.units.length) throw new Error("not a usable test file");
    if (r.pictures.some((p) => p.broken || p.crcOk === false)) throw new Error("the undamaged file does not play");
    const pictures = [];
    for (const p of r.pictures) pictures[index.get(fnv(p.unit.data))] = p;
    // where the index and the pictures lie
    const boxes = [];
    for (let i = 0; i + 8 <= bytes.length;) {
      const u32 = (k) => ((bytes[k] << 24) | (bytes[k + 1] << 16) | (bytes[k + 2] << 8) | bytes[k + 3]) >>> 0;
      const size = u32(i) === 1 ? u32(i + 8) * 2 ** 32 + u32(i + 12) : u32(i);
      boxes.push({ type: String.fromCharCode(...bytes.subarray(i + 4, i + 8)), from: i, to: i + size });
      i += size;
    }
    refs.push({ bytes, src, index, pictures, indexes: boxes.filter((b) => b.type === "moov" || b.type === "moof") });
  }
  return { files: refs, pictures: refs.flatMap((r) => r.pictures), units: refs.flatMap((r) => r.src.units), sounds: refs.reduce((n, r) => n + r.src.audio.length, 0), bytes: { length: refs.reduce((n, r) => n + r.bytes.length, 0) } };
}

const flip = (b, r, from, to, n) => { for (let k = 0; k < n; k++) b[from + r.below(to - from)] ^= 1 << r.below(8); };
const fill = (b, r, from, to, most) => { const n = 1 + r.below(Math.min(most, to - from)), i = from + r.below(to - from - n + 1); b.set(r.next() < 0.3 ? new Uint8Array(n) : r.bytes(n), i); };
const KINDS = {                                       // (bytes, rng, the picture's place) or (bytes, rng, the undamaged file)
  picture_bits: (b, r, from, to) => flip(b, r, from, to, 1 + r.below(1 + (to - from) / 2000)),
  picture_overwritten: (b, r, from, to) => { for (let n = 1 + r.below(4), k = 0; k < n; k++) fill(b, r, from, to, 4000); },
  index_bits: (b, r, f) => { const x = f.indexes[r.below(f.indexes.length)]; flip(b, r, x.from, x.to, 1 + r.below(20)); },
  index_overwritten: (b, r, f) => { const x = f.indexes[r.below(f.indexes.length)]; for (let k = 0; k < 1 + r.below(3); k++) fill(b, r, x.from, x.to, 64); },
  // sizes and counts: a number of the index gets one of the values that break readers
  index_numbers: (b, r, f) => {
    const x = f.indexes[r.below(f.indexes.length)], v = new DataView(b.buffer, b.byteOffset, b.length);
    for (let k = 0; k < 1 + r.below(4); k++) {
      const at = r.next() < 0.3 ? x.from + 4 * r.below((x.to - x.from) / 4) : sizeAt(b, r, x) + 4 * r.below(7);   // a size, or one of the first fields, where the counts are
      v.setUint32(Math.min(at, b.length - 4), [0, 1, 7, 8, 9, 0x7fffffff, 0x80000000, 0xffffffff, r.below(65536), r.below(2 ** 32)][r.below(10)]);
    }
  },
  bytes_missing: (b, r) => { const i = r.below(b.length), n = 1 + r.below(3000); return join([b.subarray(0, i), b.subarray(Math.min(b.length, i + n))]); },
  bytes_inserted: (b, r) => { const i = r.below(b.length); return join([b.subarray(0, i), r.bytes(1 + r.below(3000)), b.subarray(i)]); },
  cut_short: (b, r) => b.slice(0, r.below(b.length)),
  anywhere: (b, r) => flip(b, r, 0, b.length, 1 + r.below(200)),
};
// the place of some box's size inside an index: 4 bytes before a name of four letters
function sizeAt(b, r, x) {
  for (let i = x.from + r.below(x.to - x.from), n = 0; n < x.to - x.from; n++, i = i + 1 < x.to ? i + 1 : x.from) {
    let letters = i >= x.from + 4 && i + 4 <= x.to;
    for (let k = 0; letters && k < 4; k++) letters = b[i + k] >= 0x61 && b[i + k] <= 0x7a;
    if (letters) return i - 4;
  }
  return x.from;
}
const NAMES = Object.keys(KINDS);

export async function runCaseMP4(ref, seed, env, { strict = true } = {}) {
  const rng = new Rng(seed), kind = NAMES[seed % NAMES.length], f = ref.files[Math.floor(seed / NAMES.length) % ref.files.length];
  const only = kind.startsWith("picture_"), units = f.src.units, wrong = [];
  // the damaged pictures: units [a, z), one after the other, because sound lies between them
  const a = rng.below(units.length * 0.7), z = Math.min(units.length, a + 1 + rng.below(units.length * 0.2));
  let bytes = f.bytes.slice();
  if (only) for (let i = a; i < z; i++) { if (rng.next() < 0.6 || i === a) KINDS[kind](bytes, rng, units[i].at, units[i].at + units[i].size); }
  else bytes = KINDS[kind](bytes, rng, f) || bytes;
  let src = null;
  try { src = loadStream(bytes); } catch (e) {
    if (!MESSAGE.test(e.message)) wrong.push(`threw ${e.stack}`);
    else if (only) wrong.push(`refused: ${e.message}`);
    return { kind, wrong, counts: {}, refused: true, held: 0 };
  }
  const given = src.units.reduce((n, u) => n + u.data.length, 0) - (src.damage ? src.damage.sets : 0);
  if (given > bytes.length) wrong.push(`${given} bytes for the decoder out of ${bytes.length}`);
  const places = src.units.filter((u) => !u.hidden).map((u) => u.pts).sort((x, y) => x - y);
  let wait = 0;
  for (let i = 1; i < places.length; i++) wait = Math.max(wait, places[i] - places[i - 1]);
  let newest = -Infinity;
  for (const u of src.units) if (!u.hidden) {         // one placed far ahead would hold up all behind it
    if (newest - u.pts > 45000) { wrong.push(`a picture at ${u.pts} behind one at ${newest}`); break; }
    newest = Math.max(newest, u.pts);
  }
  if (!(wait <= PAUSE) || !Number.isFinite(src.end - src.start) || !(src.tick > 0)) wrong.push(`a wait of ${wait} ticks, ${src.start} to ${src.end}, step ${src.tick}`);
  let r = null;
  try { r = await play(src, env); } catch (e) { wrong.push(`threw ${e.stack}`); return { kind, wrong, counts: {} }; }
  let wrongFiltered = 0, wrongShown = 0;
  const seen = new Map();
  for (const p of r.pictures) {
    const i = f.index.get(fnv(p.unit.data)), same = i !== undefined && env.same(p.seen, f.pictures[i].seen);
    if (i !== undefined) seen.set(i, { p, same });
    if (!same) wrongShown++;
    if (!same && p.filtered && p.crcOk !== true) wrongFiltered++;
  }
  const good = only ? units.findIndex((u, i) => u.key && i >= z) : -1;
  if (strict && good >= 0) {
    for (let i = good; i < units.length; i++) {
      const x = seen.get(i), was = units[i];
      if (!x) { wrong.push(`picture ${i} is missing (good from ${good})`); break; }
      if (!x.same) { wrong.push(`picture ${i} is wrong (good from ${good})`); break; }
      if (x.p.filtered !== f.pictures[i].filtered) { wrong.push(`picture ${i}: filtered ${x.p.filtered} (good from ${good})`); break; }
      if (x.p.unit.pts !== was.pts || x.p.unit.hidden !== was.hidden) { wrong.push(`picture ${i}: at ${x.p.unit.pts}, not ${was.pts}`); break; }
    }
    if (src.audio.length !== f.src.audio.length || src.audio.some((s, i) => s.pts !== f.src.audio[i].pts)) wrong.push("the sound's times changed");
  }
  return { kind, wrong, checked: strict && good >= 0, wrong_shown: wrongShown, wrong_filtered: wrongFiltered, held: given, counts: r.counts };
}
