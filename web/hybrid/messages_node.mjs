// Reads access units (each: 1 byte keyframe or not, 4 bytes length, the bytes) and prints a line for each: the
// side message in it and what is in force from it on, as scripts/hybrid_broken.py `messages` does in Python.
//   node messages_node.mjs UNITS.bin
import { readFileSync } from "node:fs";
import { LevelTracker, readSide, crc32Update, DAMAGED } from "./sei.js";

const all = new Uint8Array(readFileSync(process.argv[2])), lines = [], tracker = new LevelTracker();
const data = (d) => (d ? `${d.length}:${crc32Update(0, d)}` : "0:0");
for (let i = 0; i < all.length;) {
  const n = all[i + 1] * 2 ** 24 + (all[i + 2] << 16) + (all[i + 3] << 8) + all[i + 4], au = all.subarray(i + 5, i + 5 + n);
  let line = "";
  try {
    const s = readSide(au), t = tracker.next(s, all[i] === 1);
    line = `${s === null ? "none" : s === DAMAGED ? "damaged" : `${s.version} ${s.level} ${s.crc} ${s.ident} ${data(s.data)}`} | ` +
      (t === null ? "none" : `${t.version} ${t.level} ${t.ident} ${data(t.data)} ${t.unknown ? 1 : 0}`);
  } catch (e) { line = `threw ${e.message}`; }
  lines.push(line);
  i += 5 + n;
}
process.stdout.write(lines.join("\n"));
