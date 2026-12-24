// What the player's loader reads from files, for the comparison with ffprobe (scripts/hybrid_mp4.py,
// tests/test_hybrid_mp4.py): node mp4_list.mjs FILE...; one JSON line per file.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { loadStream } from "./source.js";
import { readMP4 } from "./mp4.js";

const md5 = (b) => createHash("md5").update(b).digest("hex");
for (const file of process.argv.slice(2)) {
  const bytes = new Uint8Array(readFileSync(file)), out = { file };
  try {
    const m = readMP4(bytes);
    out.all = m.video.map((u) => [u.pts, u.key, u.hidden, md5(u.data)]);
    out.sound = m.audio.map((a) => [a.pts, a.hidden, md5(a.data)]);
    const s = loadStream(bytes);
    Object.assign(out, { container: s.container, codec: s.codec, tick: s.tick, start: s.start, end: s.end, note: s.note, damage: s.damage, config: s.audioConfig && { ...s.audioConfig, description: [...s.audioConfig.description] },
                         heard_from: Number.isFinite(s.soundFrom) ? s.soundFrom : null, played: s.audio.length, marked: s.units.flatMap((u, i) => (u.damaged ? [i] : [])), given: s.units.reduce((n, u) => n + u.data.length, 0),
                         units: s.units.map((u) => [u.pts, u.key, u.hidden, md5(u.data)]), sides: s.units.map((u) => u.own && [u.own.version, u.own.level, u.own.crc]) });
  } catch (e) { out.error = e.message; if (!/^(there is|this |the )/.test(e.message)) out.stack = e.stack; }
  console.log(JSON.stringify(out));
}
