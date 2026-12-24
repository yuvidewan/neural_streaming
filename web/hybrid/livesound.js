// Sound for the live player (docs/PLAN_hybrid.md, phase 3, live sound).
//
// The picture runs on the page's clock: due(PTS) is the moment a frame is shown. Sound is played by
// the audio device on a clock of its own, which drifts against the page's. LiveSound puts each
// decoded AAC frame on the audio clock at the moment the picture with the same timestamp is due:
//   - the audio clock is read (getOutputTimestamp: which moment of the audio clock is being heard
//     now) at every AAC frame; the median of the last readings maps page time to audio time;
//   - AAC frames follow each other without a gap or an overlap on the audio clock. When the clocks
//     have drifted so that the next one would be heard STEP_MS or more from its moment, it steps
//     back into place (a short gap, or its first samples are left out), counted in `steps`;
//   - a frame whose moment has passed is not played, counted in `late`; a hole in the stream's
//     timestamps is counted in `missing`. Neither is counted before the first sound played: a
//     viewer joins in the middle of the stream.
// The picture never waits for any of this. Page times are in ms, audio times in s, PTS in 90 kHz.

export const STEP_MS = 10;
const READINGS = 50;                                  // about a second of AAC frames
const MIN_READINGS = 10;                              // before the first sound: one reading is noisy

export class LiveSound {
  constructor(ctx, now = () => performance.now()) {
    this.ctx = ctx;
    this.now = now;
    this.due = null;                                  // pts -> page time, once the picture's clock runs
    this.waiting = [];                                // decoded before that
    this.readings = [];
    this.next = null;                                 // { pts, when }: where the next AAC frame belongs
    this.anchors = [];                                // [{ pts, when }]: a new one at every step
    this.first = null; this.last = null;              // PTS range handed to the device
    this.counts = { played: 0, late: 0, missing: 0, steps: 0, skipped_at_join: 0 };
  }

  // audio time minus page time (s), of the sound being heard now; null while the device is silent
  read() {
    if (this.ctx.state !== "running") return null;
    const t = this.ctx.getOutputTimestamp();
    return t.performanceTime > 0 && t.contextTime > 0 ? t.contextTime - t.performanceTime / 1000 : null;
  }

  // one reading; also taken a few times before the first sound comes
  sample() {
    const r = this.read();
    if (r === null) { this.readings.length = 0; return; }
    this.readings.push(r);
    if (this.readings.length > READINGS) this.readings.shift();
  }

  start(due) {
    this.due = due;
    for (const [pts, buffer] of this.waiting.splice(0)) this.push(pts, buffer);
  }

  push(pts, buffer) {
    if (!this.due) { this.waiting.push([pts, buffer]); if (this.waiting.length > 500) this.waiting.shift(); return; }
    this.sample();
    if (this.readings.length < (this.first === null ? MIN_READINGS : 1)) {
      this.next = null;                               // not started yet, or stopped by the browser
      if (this.first === null) this.counts.skipped_at_join++; else this.counts.late++;
      return;
    }
    const sorted = this.readings.slice().sort((a, b) => a - b);
    const ideal = this.due(pts) / 1000 + sorted[sorted.length >> 1];
    const n = this.next;
    let when = ideal, from = 0;
    if (n && Math.abs(pts - n.pts) <= 2) {
      const off = 1000 * (ideal - n.when);
      if (Math.abs(off) < STEP_MS) when = n.when;
      else if (this.first !== null) this.counts.steps++;
      if (when < n.when) from = n.when - when;        // stepping back: the start is already covered
    } else if (n && this.first !== null && pts > n.pts) {
      this.counts.missing += Math.max(1, Math.round((pts - n.pts) / 90000 / buffer.duration));
    }
    if (!n || when !== n.when) this.anchors.push({ pts, when });
    this.next = { pts: pts + Math.round(buffer.duration * 90000), when: when + buffer.duration };
    if (when + from < this.ctx.currentTime) {
      if (this.first === null) this.counts.skipped_at_join++; else this.counts.late++;
      return;
    }
    if (from >= buffer.duration) return;
    const s = this.ctx.createBufferSource();
    s.buffer = buffer;
    s.connect(this.ctx.destination);
    s.start(when + from, from);
    if (this.first === null) this.first = pts;
    this.last = this.next.pts;
    this.counts.played++;
  }

  // ms from the moment the sound with this timestamp is heard until now (positive: it was heard
  // before now); null if that sound is not one that was played
  heardAgo(pts) {
    const r = this.read();
    if (r === null || this.first === null || pts < this.first || pts >= this.last) return null;
    let a = this.anchors[0];
    for (const x of this.anchors) if (x.pts <= pts) a = x;
    return this.now() - 1000 * (a.when + (pts - a.pts) / 90000 - r);
  }
}

// Test sound: where each beep starts (PTS, 90 kHz) in the decoded sound, in stream order
export class BeepFinder {
  constructor(level = 0.1, quietS = 0.5) { this.level = level; this.quiet = quietS * 90000; this.lastLoud = -Infinity; this.starts = []; }
  push(pts, samples, rate) {
    for (let i = 0; i < samples.length; i++) {
      if (Math.abs(samples[i]) <= this.level) continue;
      const t = pts + i * 90000 / rate;
      if (t - this.lastLoud > this.quiet) this.starts.push(t);
      this.lastLoud = t;
    }
  }
}
