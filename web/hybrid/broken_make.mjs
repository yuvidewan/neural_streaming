// The long damaged stream of pass mark 3 of "Broken streams" (docs/PLAN_hybrid.md): every kind of damage
// for 1 to 2 s, one after the other, with 5 s of undamaged stream between them.
//   node broken_make.mjs SOURCE.ts OTHER_SIZE.ts OUT.ts OUT.json [SEED]
// OUT.json: `sends` [[seconds, from byte, to byte]] of OUT.ts as a live sender would send it (a picture at a
// time), `windows` [{ kind, from, to }] in seconds of the undamaged stream, `frames`: how many it has, `levels`:
// the filter level of each (15 = off), as the undamaged stream says.
import { readFileSync, writeFileSync } from "node:fs";
import { Reader } from "./intake.js";
import { KINDS, Rng, damage, jump } from "./damage.js";

const P = 188, FPS = 30, GAP = 5 * FPS;
const [source, otherFile, out, plan, seed] = process.argv.slice(2);
const rng = new Rng(Number(seed || 1));
let bytes = new Uint8Array(readFileSync(source));
const reader = new Reader();
const units = reader.push(bytes).concat(reader.flush()).filter((x) => x.video);
const at = units.map((u) => u.at - 1);                   // the packet each picture starts with
const windows = [];
let f = GAP;
for (const kind of [...Object.keys(KINDS), "jump", "size"]) {
  if (kind === "size") while (!units[f].key) f++;
  const n = kind === "all_lost" ? FPS : kind === "size" ? 2 * FPS : FPS + rng.below(FPS + 1);
  windows.push({ kind, a: f, b: f + n });
  f += n + GAP;
}
const frames = f;
if (frames >= units.length) throw new Error(`the source has ${units.length} pictures, ${frames + 1} are needed`);
if (!units[windows.at(-1).b].key) throw new Error("the source's keyframes are not 1 s apart");
bytes = jump(bytes, at[windows.find((w) => w.kind === "jump").a], 2 ** 31);
const parts = [], sends = [];
let size = 0;
const send = (t, b) => { if (!b.length) return; parts.push(b); sends.push([t, size, size + b.length]); size += b.length; };
const normal = (a, b) => { for (let i = a; i < b; i++) send(i / FPS, bytes.subarray((i ? at[i] : 0) * P, at[i + 1] * P)); };
let i = 0;
for (const w of windows) {
  normal(i, w.a);
  const whole = bytes.subarray(at[w.a] * P, at[w.b] * P);
  if (w.kind === "jump") w.bytes = whole;
  else if (w.kind === "size") w.bytes = new Uint8Array(readFileSync(otherFile));
  else {
    const d = damage(bytes, w.kind, rng, at[w.a], at[w.b]);
    w.bytes = d.bytes.subarray(at[w.a] * P, d.until);
  }
  const n = w.b - w.a, each = Math.ceil(w.bytes.length / n);
  for (let k = 0; k < n; k++) send((w.a + k) / FPS, w.bytes.subarray(k * each, (k + 1) * each));
  i = w.b;
}
normal(i, frames);
const all = new Uint8Array(size);
parts.forEach((b, k) => all.set(b, sends[k][1]));
writeFileSync(out, all);
writeFileSync(plan, JSON.stringify({ sends, frames, levels: units.slice(0, frames).map((u) => (u.tracked ? u.tracked.level : 15)), windows: windows.map((w) => ({ kind: w.kind, from: w.a / FPS, to: w.b / FPS })) }));
console.log(`${out}: ${frames} pictures (${(frames / FPS).toFixed(1)} s), ${size} bytes, ${windows.length} kinds of damage`);
