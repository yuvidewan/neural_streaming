// Keeps the player going when the stream is damaged (docs/PLAN_hybrid.md, "Broken streams", R20).
//
//   Timeline       the stream's timestamps (33 bits, 90 kHz, possibly damaged) -> one continuous clock
//   Reader         MPEG-TS bytes in, access units and AAC frames out, in stream order, on that clock
//   Intake         access units in, decoded pictures out, over any number of decoder failures
//   Trust          whether the decoded picture is the one the sender filtered
//   SoundIntake    Intake for AAC frames
// None of them throws on any input, and none waits for something that may never come.

import { codecString } from "./filter.js";
import { LevelTracker } from "./sei.js";
import { TSDemuxer } from "./ts.js";

const WRAP = 2 ** 33;
const NEAR = 45000;                                   // 0.5 s: a timestamp this near its place is believed
const GAP = 900000;                                   // 10 s: the longest hole that can be real
const AGREE = 3;                                      // so many timestamps in a row must agree on a new place
                                                      // (one fewer where packets are known to be lost)

const near = (value, place) => value + WRAP * Math.round((place - value) / WRAP);
const median = (x) => x.slice().sort((a, b) => a - b)[(x.length - 1) >> 1];

export class Timeline {
  constructor(live = false, step = 3000) {
    this.live = live;
    this.step = step; this.steps = [];
    this.offset = 0;                                  // added to the stream's timestamps
    this.last = null; this.odd = null;                // video: the last place; timestamps that disagree with it
    this.lastSound = null; this.oddSound = null;
    this.home = null; this.even = 0;                  // the clock when it last ran evenly, for 2 s
    this.reorders = false;                            // pictures are sent in another order than shown
    this.hole = false;                                // pictures are missing before the last one placed
    this.counts = { corrected: 0, jumps: 0 };
  }

  // The place of a picture's timestamp (null: it had none). `gap`: the stream is known to have lost
  // something before it. `now`: the place a picture arriving now belongs to (live only). `next`: the
  // timestamp of the picture behind it, if known.
  video(raw, gap = false, now = null, next = null) {
    this.hole = false;
    if (this.last === null) {
      this.last = raw === null ? 0 : raw;
      this.home = { place: this.last, n: 0, offset: 0, step: this.step };
      return this.last;
    }
    if (this.home && ++this.home.n * this.home.step > 4 * NEAR) this.home = null;
    const want = this.last + this.step, limit = now === null ? Infinity : now + 2 * NEAR;
    let v = want, believed = false, before = false, known = false;       // pictures are missing before this one; or before an odd one, noticed there
    if (raw === null) this.counts.corrected++;
    else {
      const u = near(raw + this.offset, want), ahead = u - this.last;
      const forward = ahead > 0 && ahead <= GAP && u <= limit;
      if (u <= limit && (Math.abs(u - want) <= NEAR || Math.abs(ahead) <= NEAR)) {
        v = u; this.odd = null; believed = true;
        this.even = Math.abs(u - want) <= this.step / 10 ? this.even + 1 : 0;
        if (this.even >= 3) this.home = { place: u, n: 0, offset: this.offset, step: this.step };
      } else {
        this.even = 0;
        // two in a row go together: a few pictures apart, or as far apart as the two before them
        const few = 4 * (this.steps.length < 3 ? Math.min(this.step, 3000) : this.step);
        const together = (by, before) => Math.abs(by) <= few || (by > 0 && by <= GAP && Math.abs(by - before) <= by / 5);
        const o = this.odd, by = o ? near(u, o.u) - o.u : 0, follows = o !== null && together(by, o.by);
        const seconded = next !== null && together(near(next + this.offset, u) - u, by);
        known = follows && o.hole && by > 0 && by <= 1.9 * this.step;
        before = forward && seconded && !known;
        this.odd = { u, by, count: follows ? o.count + 1 : 1, hole: before || known };
        const agree = this.odd.count + (seconded ? 1 : 0);
        if (agree < (gap ? AGREE - 1 : AGREE)) this.counts.corrected++;
        else {
          this.odd = null; believed = true;
          if (by > NEAR) { this.step = by; this.steps = [by]; }          // fewer than two pictures a second
          const h = this.home, place = h ? h.place + h.n * h.step : 0;
          const back = h ? near(raw + h.offset, place) : 0;
          if (h && Math.abs(back - place) <= NEAR && back <= limit) {     // what came since was damage
            v = back;
            this.offset = h.offset;
            this.lastSound = null;
          } else if (forward) v = u;
          else {                                      // the sender's clock was changed: go on from here
            if (now !== null) v = Math.max(want, now);
            this.offset += v - u;
            this.lastSound = null;
            this.counts.jumps++;
          }
        }
      }
    }
    v = Math.min(v, limit);
    const d = v - this.last;
    if (d < 0 && d >= -NEAR) this.reorders = true;
    this.hole = !this.reorders && this.steps.length > 0 && (before || (d > 1.9 * this.step && !known));
    if (believed && d > 0 && d <= NEAR) {           // a damaged timestamp says nothing about the spacing
      this.steps.push(d);
      if (this.steps.length > 9) this.steps.shift();
      this.step = median(this.steps);
    }
    this.last = v;
    return v;
  }

  // The place of a sound frame `length` ticks long, or null if it has none that can be believed.
  // One that does not go on where the last one ended waits for another packet (`at`) to agree. Live, it
  // must be near the picture; a file may hold its sound anywhere, even behind all pictures.
  sound(raw, length = 1920, at = 0) {
    if (raw === null || this.last === null) return null;
    const u = near(raw + this.offset, this.last);
    if (this.lastSound === null || Math.abs(u - this.lastSound - length) > NEAR / 5) {
      const far = Math.abs(u - this.last) > 6 * NEAR;
      if (far && this.live) return null;
      if (far || this.lastSound !== null) {
        const o = this.oddSound, follows = o && Math.abs(u - o.u - length) <= NEAR / 5;
        this.oddSound = { u, at: follows ? o.at : at };
        if (!follows || at === o.at) return null;
      }
    }
    this.oddSound = null; this.lastSound = u;
    return u;
  }
}

// push(chunk) and flush() return what is complete, in stream order: { video: true, data, key, damaged,
// repeated, hole, pts, own, tracked } (hole: by the timestamps, pictures are missing right before or behind it, so
// it may be wrong; own, tracked: the side message in it, and the one in force) and
// { video: false, data, pts, config }. pts: its place on the Timeline; null: a sound frame without one.
export class Reader {
  constructor(live = false) { this.demux = new TSDemuxer(); this.timeline = new Timeline(live); this.tracker = new LevelTracker(); this.unplaced = []; this.recent = []; this.repeats = false; }

  push(chunk, now = null) { return this._ordered(this.demux.push(chunk), now); }
  flush(now = null) { return this._ordered(this.demux.flush(), now); }

  // in a file there is time: the sound that waited for this frame's agreement gets its place, too
  _before(item, raw, length) {
    if (item.pts === null) { this.unplaced.push({ item, raw }); return; }
    for (let place = item.pts - length, u = this.unplaced.pop(); u; place -= length, u = this.unplaced.pop()) {
      const p = u.raw === null ? NaN : near(u.raw + this.timeline.offset, place);
      if (!(Math.abs(p - place) <= NEAR / 5)) break;
      u.item.pts = p;
    }
    this.unplaced = [];
  }

  _ordered({ video, audio }, now) {
    const out = [];
    let k = 0;
    const sounds = (before) => {
      for (; k < audio.length && audio[k].at < before; k++) {
        const { data, pts, at, config } = audio[k], length = 92160000 / config.sampleRate;
        const item = { video: false, data, config, pts: this.timeline.sound(pts, length, at) };
        out.push(item);
        if (!this.timeline.live) this._before(item, pts, length);
      }
    };
    for (const v of video) {
      sounds(v.at);
      // back to a timestamp there was already: a stretch of the stream came twice (its packet counters may fit by chance),
      // and what its pictures refer to is no longer what the decoder has. It is noticed where it begins.
      const last = this.recent[this.recent.length - 1], back = v.pts !== null && this.recent.includes(v.pts);
      const repeated = back && (this.repeats || near(v.pts, last) <= last), twice = repeated && !this.repeats;
      this.repeats = repeated;
      if (v.pts !== null && this.recent.push(v.pts) > 64) this.recent.shift();
      const t = this.timeline, reorders = t.reorders, pts = t.video(v.pts, v.damaged, now, v.next);
      if (repeated) t.reorders = reorders;
      const behind = v.pts !== null && v.next !== null && !t.reorders && t.steps.length > 0 && near(v.next, v.pts) - v.pts > 1.9 * t.step;
      out.push({ video: true, data: v.data, key: v.key, damaged: v.damaged || twice, repeated, hole: t.hole || behind, pts, at: v.at,
                 ...this.tracker.read(v.data, v.key) });
    }
    sounds(Infinity);
    return out;
  }
}

function tryCodec(data) { try { return codecString(data); } catch (e) { return null; } }

// make(output, error) returns a VideoDecoder; config: what configure() gets besides the codec.
// feed() takes { data, key, damaged, ... }; next() returns { frame, unit, broken } or null. `broken`:
// something before this picture was damaged or lost, so it may be wrong although it decoded.
const PATIENCE = 5000;                                // ms: a decoder silent this long has failed

export class Intake {
  constructor(make, config = {}, { onPicture = () => {}, now = () => performance.now(), log = () => {}, patience = PATIENCE } = {}) {
    Object.assign(this, { make, config, onPicture, now, log, patience });
    this.decoder = null; this.codec = null;
    this.id = 0;
    this.waiting = new Map();                         // id -> unit, given to the decoder
    this.notices = [];                                // ids from which on something is known to be damaged
    this.pictures = [];
    this.reorders = false;                            // pictures come out in another order than they go in
    this.newest = -1; this.sent = -Infinity;
    this.silentSince = null; this.silent = 0;
    this.counts = { fed: 0, pictures: 0, lost: 0, waiting_for_keyframe: 0, decoder_errors: 0, decoders: 0 };
  }

  room(pictures = 6, queue = 4) { return this.pictures.length < pictures && (!this.decoder || this.decoder.decodeQueueSize < queue); }

  // gives up on a decoder that takes units and returns nothing
  check() {
    if (!this.decoder || !this.silent || this.now() - this.silentSince <= this.patience) return;
    if (this.silent >= 30 || this.decoder.decodeQueueSize >= 4) this._failed(this.decoder, "no pictures");
  }

  _notice(id) { if (this.notices[this.notices.length - 1] !== id) this.notices.push(id); }

  feed(unit) {
    this.check();
    this.counts.fed++;
    this._give(unit);
  }

  _give(unit) {
    const id = this.id++;
    unit.missed = false;                              // set when its picture is overdue
    if (this.sent > unit.pts && !unit.repeated) this.reorders = true;
    this.sent = unit.pts;
    if (unit.damaged) this._notice(id);
    const codec = unit.key ? tryCodec(unit.data) : null;
    if (!this.decoder && !(codec && this._open(codec))) {
      this.counts.waiting_for_keyframe++;
      this.notices = [id + 1];
      return;
    }
    const decoder = this.decoder;
    try {
      if (codec && codec !== this.codec) { decoder.configure({ codec, ...this.config }); this.codec = codec; }
      this.waiting.set(id, unit);
      if (!this.silent++) this.silentSince = this.now();
      decoder.decode(new EncodedVideoChunk({ type: unit.key ? "key" : "delta", timestamp: id, data: unit.data }));
    } catch (e) { this._failed(decoder, e.message); }
  }

  _open(codec) {
    let decoder = null;
    try {
      decoder = this.make((frame) => this._picture(decoder, frame), (e) => this._failed(decoder, e.message));
      this.decoder = decoder; this.codec = codec; this.silent = 0;
      this.counts.decoders++;
      decoder.configure({ codec, ...this.config });
    } catch (e) { this._failed(decoder, e.message); }
    return this.decoder !== null;
  }

  _failed(decoder, why) {
    if (decoder !== this.decoder) return;             // an old one
    this.decoder = null;
    this.counts.decoder_errors++;
    // The unit it failed on is one of these, most likely the first, or one whose picture is already out
    // (Chrome's hardware decoder gives a damaged unit's picture and fails after it, 2026-12-24). So a
    // keyframe behind the first is still good, and one that is the first gets a second chance, if no
    // picture behind that keyframe has come out: then everything from it on is here.
    const units = [...this.waiting.values()], ids = [...this.waiting.keys()];
    const k = units.findIndex((u, i) => (i > 0 || !u.again) && u.key && ids[i] > this.newest), again = k < 0 ? [] : units.slice(k);
    if (again.length) again[0].again = true;
    this.counts.lost += units.length - again.length;
    this.waiting.clear();
    this._notice(this.id);                            // whatever comes next
    this.log(`decoder: ${why}; going on at the next keyframe`);
    try { if (decoder && decoder.state !== "closed") decoder.close(); } catch (e) { /* closed */ }
    this.sent = -Infinity;                            // given again is not reordered
    for (const u of again) this._give(u);
    this.onPicture();
  }

  _picture(decoder, frame) {
    const id = frame.timestamp, unit = this.waiting.get(id);
    if (decoder !== this.decoder || !unit) { frame.close(); return; }
    this.waiting.delete(id);
    this.silent = 0;
    let broken = false;
    if (id < this.newest) this.reorders = true;
    // units before this one that gave no picture. Behind a keyframe, or 32 units back, they never
    // will; the others may still come if the stream reorders its pictures.
    for (const [old, u] of this.waiting) {
      if (old >= id) break;
      const over = unit.key || id - old > 32;
      if (!u.missed && (over || !this.reorders)) { u.missed = true; broken = true; }
      if (over) { this.waiting.delete(old); this.counts.lost++; }
    }
    this.newest = Math.max(this.newest, id);
    if (this.notices.length && this.notices[0] <= id) { broken = true; this.notices = this.notices.filter((n) => n > id); }
    this.counts.pictures++;
    this.pictures.push({ frame, unit, broken });
    this.onPicture();
  }

  next() { return this.pictures.shift() || null; }

  // no more units: the pictures still in the decoder
  async finish() {
    for (let decoder = null; this.decoder && this.decoder !== decoder;) {      // again after a failure
      decoder = this.decoder;
      let timer = null;
      try {
        await Promise.race([decoder.flush(), new Promise((r) => { timer = setTimeout(r, this.patience); })]);
      } catch (e) { this._failed(decoder, e.message); }
      clearTimeout(timer);
    }
    this.counts.lost += this.waiting.size;
    this.waiting.clear();
  }

  close() {
    for (const p of this.pictures.splice(0)) p.frame.close();
    const decoder = this.decoder;
    this.decoder = null;
    try { if (decoder && decoder.state !== "closed") decoder.close(); } catch (e) { /* closed */ }
  }
}

// Whether a decoded picture is the one the sender filtered. A message's CRC decides for its picture and
// those up to the next message (R12). After damage that was noticed (Intake's `broken`) only a keyframe
// whose CRC is right brings the trust back: pictures after another one may still refer to wrong ones.
export class Trust {
  constructor() { this.reset(); }
  reset() { this.on = false; this.doubt = false; }
  // crcOk: null without a message. known: the player has the version the message names
  picture(key, broken, crcOk, known) {
    if (broken) { this.on = false; this.doubt = true; }
    if (crcOk !== null) {
      if (crcOk && known && (!this.doubt || key)) { this.on = true; this.doubt = false; }
      else this.on = false;
    }
    return this.on;
  }
}

// make(config, error) returns a configured AudioDecoder. AAC frames do not refer to each other, so a
// new decoder can go on at the next frame. Behind a gap there must be a new one: Chrome's counts its
// output's timestamps on from the first frame it was given, so everything after lost sound came out
// labelled too early, by as much as was lost (2026-12-24).
export class SoundIntake {
  constructor(make, log = () => {}) {
    Object.assign(this, { make, log });
    this.decoder = null; this.config = null; this.expected = NaN;
    this.count = NaN;                                 // where the decoder, which counts on from its first frame, is
    this.leaving = null;                              // the flush of the last decoder that was left
    this.counts = { fed: 0, decoder_errors: 0 };
  }

  feed(chunk, config, pts) {
    this.counts.fed++;
    const length = 92160000 / config.sampleRate;
    if (this.config !== config || !(Math.abs(pts - this.expected) < 90) || !(Math.abs(pts - this.count) < 450)) { this._leave(); this.count = pts; }
    this.config = config; this.expected = pts + length; this.count += length;
    try {
      if (!this.decoder) {
        let decoder = null;
        decoder = this.make(config, (e) => { if (decoder === this.decoder) this._failed(e); });
        this.decoder = decoder;
      }
      this.decoder.decode(chunk());
    } catch (e) { this._failed(e); }
  }

  // the old decoder still gives what it has
  _leave() {
    const old = this.decoder;
    this.decoder = null;
    if (!old) return;
    const close = () => { try { old.close(); } catch (e) { /* closed */ } };
    this.leaving = old.flush().then(close, close);
  }

  _failed(e) {
    this.counts.decoder_errors++;
    this.log(`sound decoder: ${e.message}`);
    this.close();
  }

  async finish() {
    this._leave();
    let timer = null;
    await Promise.race([this.leaving, new Promise((r) => { timer = setTimeout(r, PATIENCE); })]);
    clearTimeout(timer);
  }

  close() {
    const decoder = this.decoder;
    this.decoder = null;
    try { if (decoder && decoder.state !== "closed") decoder.close(); } catch (e) { /* closed */ }
  }
}
