// Plays damaged copies of a short stream through the player's own reading and recovery code and
// compares every picture with the undamaged stream's (docs/PLAN_hybrid.md, "Broken streams", pass
// marks 1 and 2). The decoder comes from the caller: the browser's (broken.html) or a pretended one
// under Node (tests/test_hybrid_broken.py). Everything is repeatable from the case's number.

import { Reader, Intake, Trust } from "./intake.js";
import { OFF, nalUnits } from "./sei.js";
import { KINDS, Rng, damage, jump, join } from "./damage.js";

const P = 188;
export const fnv = (b) => { let h = 0x811c9dc5; for (let i = 0; i < b.length; i++) h = Math.imul(h ^ b[i], 0x01000193); return `${h >>> 0}:${b.length}`; };
// a unit without its SEI messages, which no decoder looks at: what decides its picture
const pictureOf = (data) => fnv(join(nalUnits(data).filter((n) => (n[0] & 0x1f) !== 6)));

// One stream through reader and decoder. look(frame) -> { crc(), ... }, whatever the caller compares.
// other: this stream was put in front of or into the main one, so its pictures are not looked up.
export async function play(bytes, env, rng, live = false) {
  let wake = null, most = 0;
  const notify = () => { if (wake) { const w = wake; wake = null; w(); } };
  const reader = new Reader(live), trust = new Trust(), out = [], sounds = [];
  const intake = new Intake(env.make, env.config, { onPicture: notify, patience: env.patience });
  const units = [];
  const take = async () => {
    for (let p = intake.next(); p; p = intake.next()) {
      const seen = await env.look(p.frame);
      p.frame.close();
      const crcOk = p.unit.own ? seen.crc(p.unit) === p.unit.own.crc : null;
      const on = trust.picture(p.unit.key, p.broken, crcOk, true);
      out.push({ unit: p.unit, seen, crcOk, broken: p.broken, filtered: on && !!p.unit.tracked && p.unit.tracked.level !== OFF });
    }
  };
  const give = async (items) => {
    for (const x of items) {
      if (!x.video) { sounds.push(x); continue; }
      if (x.hole) x.damaged = true;
      units.push(x);
      while (!intake.room()) {
        if (!intake.pictures.length) {
          let timer = null;
          await new Promise((r) => { wake = r; timer = setTimeout(notify, 50); });
          clearTimeout(timer);
        }
        await take();
        intake.check();
      }
      intake.feed(x);
    }
  };
  for (let i = 0; i < bytes.length;) {
    const n = 1 + rng.below(rng.next() < 0.5 ? 400 : 60000);
    await give(reader.push(bytes.subarray(i, i + n)));
    i += n;
    let held = reader.demux.rest.length;
    for (const x of reader.demux.pending.values()) held += x.bytes;
    for (const u of intake.waiting.values()) held += u.data.length;
    most = Math.max(most, held);
  }
  await give(reader.flush());
  await intake.finish();
  await take();
  intake.close();
  return { pictures: out, units, sounds, counts: intake.counts, timeline: reader.timeline.counts, lost: reader.demux.lost, held: most };
}

// The undamaged stream's units and pictures, to compare with
export async function reference(bytes, env) {
  const r = await play(bytes, env, new Rng(1));
  const index = new Map(r.units.map((u, i) => [pictureOf(u.data), i]));
  if (index.size !== r.units.length || r.pictures.length !== r.units.length) throw new Error("not a usable test stream");
  if (r.pictures.some((p, i) => p.unit !== r.units[i] || p.broken || (p.crcOk === false))) throw new Error("the undamaged stream does not play");
  return { bytes, index, units: r.units, pictures: r.pictures, packets: bytes.length / P, sounds: r.sounds.length };
}

const NAMES = [...Object.keys(KINDS), "joined", "jump", "size"];

// Case number `seed`: what is done to the stream, and from which unit on it must be right again
export function makeCase(ref, seed, other = null) {
  const rng = new Rng(seed), kind = NAMES[seed % NAMES.length];
  if (kind === "joined") {
    const from = 1 + rng.below(ref.bytes.length * 0.6 | 0), start = Math.ceil(from / P);
    return { kind, rng, bytes: ref.bytes.slice(from), good: ref.units.findIndex((u) => u.key && u.at - 1 >= start && tablesAfter(ref, start) < u.at), lost: true };
  }
  const from = 3 + rng.below(ref.packets * 0.6 | 0);
  if (kind === "jump") {
    const by = Math.floor((rng.next() - 0.5) * 2 ** 32);
    return { kind, rng, bytes: jump(ref.bytes, from, by), good: ref.units.findIndex((u) => u.key && u.at - 1 >= from), moved: true };
  }
  if (kind === "size" && other) {                       // another picture size, then back
    const k = ref.units.filter((u) => u.key)[1].at - 1;
    return { kind, rng, bytes: join([ref.bytes.subarray(0, k * P), other, ref.bytes.subarray(0, 2 * P), ref.bytes.subarray(k * P)]),
             good: ref.units.findIndex((u) => u.at - 1 >= k), moved: true };
  }
  const name = KINDS[kind] ? kind : "bits";
  const to = Math.min(ref.packets, from + 1 + rng.below(ref.packets * 0.25 | 0));
  return { kind: name, rng, bytes: damage(ref.bytes, name, rng, from, to).bytes, lost: !!KINDS[name].lost,
           moved: ref.units[0].at - 1 >= from,          // the first timestamp itself, which the others start from
           good: ref.units.findIndex((u) => u.key && u.at - 1 >= to) };
}
// the packet of the first PMT behind packet `from`: before it, a viewer cannot know the streams
function tablesAfter(ref, from) {
  const b = ref.bytes, pid = (k) => ((b[k * P + 1] & 0x1f) << 8) | b[k * P + 2];
  let pat = false;
  for (let k = from; k < ref.packets; k++) {
    if (pid(k) === 0) pat = true;
    else if (pat && pid(k) >= 0x1000 && pid(k) < 0x1fff) return k + 1;
  }
  return Infinity;
}

// Runs one case; returns a list of what was wrong (empty: passed). strict: the decoder makes no
// mistakes of its own, so everything from `good` on must be there.
export async function runCase(ref, seed, env, { strict = true, other = null } = {}) {
  const c = makeCase(ref, seed, other), wrong = [];
  let r = null;
  try { r = await play(c.bytes, env, c.rng); } catch (e) { return { kind: c.kind, wrong: [`threw ${e.message} ${e.stack}`], counts: {} }; }
  let wrongFiltered = 0, wrongShown = 0, corrected = 0, wrongCorrection = 0;
  const seen = new Map();
  for (const p of r.pictures) {
    const i = ref.index.get(pictureOf(p.unit.data));
    const same = i !== undefined && env.same(p.seen, ref.pictures[i].seen);
    if (i !== undefined) seen.set(i, { p, same });
    if (i === undefined && c.kind === "size" && !p.broken && p.crcOk !== false) continue;     // the other stream's own
    if (!same) wrongShown++;
    if (!same && p.filtered && p.crcOk !== true) wrongFiltered++;
    // a picture filtered with another correction (or none) than the sender's
    if (i !== undefined && p.filtered) {
      const mine = p.unit.tracked.data, theirs = ref.units[i].tracked.data;
      if (mine) corrected++;
      if (fnv(mine || []) !== fnv(theirs || [])) wrongCorrection++;
    }
  }
  if (wrongCorrection) wrong.push(`${wrongCorrection} pictures with a wrong correction`);
  if (c.lost && wrongFiltered) wrong.push(`${wrongFiltered} wrong pictures filtered after a loss`);
  if (r.held > 16 << 20) wrong.push(`${r.held} bytes held`);
  if (strict && c.good >= 0) {
    for (let i = c.good; i < ref.units.length; i++) {
      const x = seen.get(i);
      if (!x) { wrong.push(`picture ${i} is missing (good from ${c.good})`); break; }
      if (!x.same) { wrong.push(`picture ${i} is wrong (good from ${c.good})`); break; }
      if (x.p.filtered !== ref.pictures[i].filtered) { wrong.push(`picture ${i}: filtered ${x.p.filtered} (good from ${c.good})`); break; }
      const step = i > c.good + 3 ? x.p.unit.pts - seen.get(i - 1).p.unit.pts : null;
      if (step !== null && step !== ref.units[i].pts - ref.units[i - 1].pts) { wrong.push(`picture ${i}: ${step} ticks after the last (good from ${c.good})`); break; }
      if (i > c.good + 3 && !c.moved && x.p.unit.pts !== ref.units[i].pts) { wrong.push(`picture ${i}: at ${x.p.unit.pts}, not ${ref.units[i].pts}`); break; }
    }
  }
  if (env.trace) env.trace(r, ref, (u) => ref.index.get(pictureOf(u.data)));
  return { kind: c.kind, wrong, checked: strict && c.good >= 0, wrong_shown: wrongShown, wrong_filtered: wrongFiltered, corrected, wrong_correction: wrongCorrection, held: r.held, counts: r.counts };
}

export async function runMany(ref, from, count, env, options = {}, parallel = 1) {
  const total = { cases: 0, checked: 0, kinds: {}, failures: [], wrong_shown: 0, wrong_filtered: 0, corrected: 0, wrong_correction: 0, held: 0, decoder_errors: 0, pictures: 0, unfinished: 0 };
  let next = from;
  const worker = async () => {
    while (next < from + count) {
      const seed = next++;
      let timer = null;
      const r = await Promise.race([(options.run || runCase)(ref, seed, env, options),
        new Promise((done) => { timer = setTimeout(() => done({ kind: "?", wrong: ["did not finish in 30 s"], counts: {}, late: true }), 30000); })]);
      clearTimeout(timer);
      total.cases++;
      if (r.checked) total.checked++;
      if (r.refused) total.refused = (total.refused || 0) + 1;
      if (r.late) total.unfinished++;
      const k = total.kinds[r.kind] || (total.kinds[r.kind] = { cases: 0, failed: 0, wrong_shown: 0, wrong_filtered: 0, corrected: 0, wrong_correction: 0, decoder_errors: 0 });
      k.cases++;
      for (const key of ["wrong_shown", "wrong_filtered", "corrected", "wrong_correction"]) { total[key] += r[key] || 0; k[key] += r[key] || 0; }
      k.decoder_errors += r.counts.decoder_errors || 0;
      total.decoder_errors += r.counts.decoder_errors || 0;
      total.pictures += r.counts.pictures || 0;
      total.held = Math.max(total.held, r.held || 0);
      if (r.wrong.length) { k.failed++; if (total.failures.length < 200) total.failures.push({ seed, kind: r.kind, wrong: r.wrong }); }
      if (options.progress) options.progress(total);
      // a pretended decoder answers without ever letting the event loop turn: then no timer ends, and what
      // they hold piled up to 6 GB in 25,000 cases (it brought the machine down, 2026-12-24)
      if (total.cases % 20 === 0) await new Promise((r) => setTimeout(r, 0));
    }
  };
  await Promise.all(Array.from({ length: parallel }, worker));
  return total;
}
