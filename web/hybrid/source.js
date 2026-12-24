// A whole file -> what the player plays (docs/PLAN_hybrid.md; R19, R20): access units with their places
// on a 90 kHz clock, and the sound if there is any. MPEG-TS (ts.js, intake.js), MP4 (mp4.js) or raw
// H.264. Throws only with a message for the viewer.

import { accessUnits, codecString } from "./filter.js";
import { readSide, LevelTracker } from "./sei.js";
import { isTS } from "./ts.js";
import { isMP4, readMP4 } from "./mp4.js";
import { Reader } from "./intake.js";

export const playable = (u) => { if (!u.key) return false; try { return !!codecString(u.data); } catch (e) { return false; } };

function fromTS(bytes) {
  const reader = new Reader(), all = reader.push(bytes).concat(reader.flush());
  const units = all.filter((x) => x.video), reorders = reader.timeline.reorders;
  if (!reorders) for (const u of units) if (u.hole) u.damaged = true;
  return { container: "mpegts", units, audio: all.filter((x) => !x.video && x.pts !== null), reorders,
           damage: () => ({ lost_packets: reader.demux.lost, ...reader.timeline.counts }) };
}

const withSide = (units) => {
  const tracker = new LevelTracker();
  return units.map((u) => { const own = readSide(u.data); return { ...u, own, tracked: tracker.next(own) }; });
};

function fromMP4(bytes) {
  const m = readMP4(bytes);
  if (m.why) throw new Error(m.why);
  // sound that is cut out goes, but not the frame before the start, which the decoder needs
  const audio = m.audio.filter((a) => !a.hidden || a.pts < m.soundFrom);
  return { container: "mp4", units: withSide(m.video), audio, note: m.note,
           soundFrom: m.soundFrom, damage: () => m.counts };
}

export function loadStream(bytes, fps = 30) {
  if (!bytes.length) throw new Error("this file is empty");
  const src = isTS(bytes) ? fromTS(bytes) : isMP4(bytes) ? fromMP4(bytes)
    : { container: "annexb", audio: [], units: withSide(accessUnits(bytes).map((u, i) => ({ ...u, pts: Math.round(i * 90000 / fps) }))) };
  let units = src.units;
  if (src.container === "mpegts") {
    // a picture placed behind later ones was put there by a damaged timestamp
    let least = Infinity;
    for (let i = units.length - 1; i >= 0; i--) {
      const u = units[i];
      if (u.pts > least + (src.reorders ? 45000 : 0)) u.pts = least;
      least = Math.min(least, u.pts);
    }
  }
  const first = units.findIndex(playable);
  if (first >= 0) units = units.slice(first);
  if (first < 0 || units.every((u) => u.hidden)) throw new Error("there is no playable H.264 video in this file");
  // the time from one frame to the next: the mean, or the usual step where frames are missing
  const places = units.filter((u) => !u.hidden).map((u) => u.pts).sort((a, b) => a - b);
  const mean = (places[places.length - 1] - places[0]) / (places.length - 1);
  const usual = places.slice(1).map((p, i) => p - places[i]).filter((d) => d > 0).sort((a, b) => a - b);
  const step = usual.length ? usual[(usual.length - 1) >> 1] : 90000 / fps;
  const tick = Math.abs(mean - step) <= 0.02 * step ? mean : step;
  return { container: src.container, units, audio: src.audio, audioConfig: src.audio.length ? src.audio[0].config : null,
           soundFrom: src.soundFrom ?? -Infinity, note: src.note || null,
           codec: codecString(units[0].data), start: places[0], tick, end: places[places.length - 1] + tick, damage: src.damage ? src.damage() : null };
}
