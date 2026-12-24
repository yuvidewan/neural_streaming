// MPEG-TS demuxer for the player (docs/PLAN_hybrid.md, R19: timestamps come from the container;
// R20: fuzzed, it must never throw). Reads the PAT and PMT, the first H.264 stream (type 0x1B)
// and the first AAC stream in ADTS (type 0x0F), reassembles their PES packets and returns
//   video: [{ data: Uint8Array (one access unit, Annex B, as muxed), pts, dts, key, damaged, at, next }]
//   audio: [{ data: Uint8Array (one raw AAC frame, ADTS header removed), pts, at, config }]
//   audioConfig: { sampleRate, channels, objectType, description (AudioSpecificConfig) } | null
// Timestamps are in 90 kHz ticks (33-bit, as Numbers), null where there is none or it is malformed.
// `at` counts packets, for the order of the two; `next`: the timestamp of the unit that follows. `damaged`: packets were lost in the unit or just
// before it (the continuity counters say so), or it does not begin as one (a wrong length in its header). Malformed packets are skipped; a table (PAT, PMT)
// counts only if its CRC is right, so that a damaged one cannot send the player to another stream.

const SAMPLE_RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

function readPts(b, i) {
  // 5 bytes: 3 bits, marker, 15 bits, marker, 15 bits, marker
  if (!(b[i] & 1) || !(b[i + 2] & 1) || !(b[i + 4] & 1)) return null;
  return (((b[i] >> 1) & 0x07) * 1073741824) + (b[i + 1] << 22 >>> 0) + ((b[i + 2] >> 1) << 15)
    + (b[i + 3] << 7) + (b[i + 4] >> 1);
}

const CRC = (() => {                             // of MPEG-TS tables: polynomial 0x04C11DB7, not reflected
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n << 24;
    for (let k = 0; k < 8; k++) c = c & 0x80000000 ? (c << 1) ^ 0x04c11db7 : c << 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function tableOk(b, s, end) {                    // a section with its CRC at the end gives 0
  let c = 0xffffffff;
  for (let i = s; i < end; i++) c = ((c << 8) ^ CRC[((c >>> 24) ^ b[i]) & 0xff]) >>> 0;
  return c === 0;
}

function concat(parts) {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// the timestamp in a PES header, or null
function ptsOf(pes) {
  return pes.length >= 14 && pes[0] === 0 && pes[1] === 0 && pes[2] === 1 && pes[7] & 0x80 ? readPts(pes, 9) : null;
}

// PES packet -> { payload, pts, dts } or null
function parsePes(pes) {
  if (pes.length < 9 || pes[0] !== 0 || pes[1] !== 0 || pes[2] !== 1) return null;
  const flags = pes[7] >> 6;
  const headerLen = pes[8];
  const start = 9 + headerLen;
  if (start > pes.length) return null;
  let pts = null, dts = null;
  if (flags & 2) {
    if (14 > pes.length) return null;
    pts = readPts(pes, 9);
    dts = pts;
    if (flags === 3) {
      if (19 > pes.length) return null;
      dts = readPts(pes, 14);
    }
  }
  return { payload: pes.subarray(start), pts, dts };
}

// an access unit begins with a start code
function begins(au) {
  let zeros = 0;
  while (au[zeros] === 0) zeros++;
  return zeros >= 2 && au[zeros] === 1;
}

function hasIdr(au) {
  for (let i = 0; i + 3 < au.length; i++) {
    if (au[i] === 0 && au[i + 1] === 0 && au[i + 2] === 1 && (au[i + 3] & 0x1f) === 5) return true;
  }
  return false;
}

// ADTS frames -> raw AAC frames with their timestamps. A header counts only if the frame it announces
// ends at another header or at the end of the packet, and the configuration changes only when three
// frames in a row agree on a new one; frames of any other configuration are left out.
const adts = (b, i) => b[i] === 0xff && (b[i + 1] & 0xf6) === 0xf0;
function splitAdts(payload, pts, at, out, state) {
  let i = 0;
  let k = 0;
  while (i + 7 <= payload.length) {
    if (!adts(payload, i)) { i++; continue; }
    const objectType = (payload[i + 2] >> 6) + 1;
    const sfIndex = (payload[i + 2] >> 2) & 0x0f;
    const channels = ((payload[i + 2] & 1) << 2) | (payload[i + 3] >> 6);
    const frameLen = ((payload[i + 3] & 3) << 11) | (payload[i + 4] << 3) | (payload[i + 5] >> 5);
    const headerLen = payload[i + 1] & 1 ? 7 : 9;
    const end = i + frameLen;
    if (sfIndex >= SAMPLE_RATES.length || channels < 1 || frameLen <= headerLen || end > payload.length
        || (end + 1 < payload.length && !adts(payload, end))) { i++; continue; }
    const sampleRate = SAMPLE_RATES[sfIndex];
    const asc = (objectType << 11) | (sfIndex << 7) | (channels << 3);
    if (asc !== state.asc) {
      state.votes = asc === state.other ? state.votes + 1 : 1;
      state.other = asc;
      if (state.asc === null || state.votes >= 3) {
        state.asc = asc;
        state.config = { sampleRate, channels, objectType, description: Uint8Array.from([asc >> 8, asc & 0xff]) };
      }
    } else state.votes = 0;
    if (asc === state.asc) {
      const framePts = pts === null ? null : pts + Math.round(k * 1024 * 90000 / sampleRate);
      out.push({ data: payload.slice(i + headerLen, end), pts: framePts, at, config: state.config });
    }
    i = end;
    k++;
  }
}

const MAX_PES = 8 << 20;                         // no picture is larger; a longer one is damage

// Incremental: push(chunk) takes any slice of the stream and returns the access units and audio
// frames completed so far ({ video, audio }); a video access unit is complete when the next PES
// on its stream starts (one frame later in a live stream); flush() returns the rest.
export class TSDemuxer {
  constructor() {
    this.pmtPids = new Set();
    this.program = -1;                           // the PMT the streams were taken from
    this.videoPid = -1; this.audioPid = -1;
    this.pending = new Map();                    // pid -> { parts, bytes, damaged, at } of the PES being built
    this.audioState = { config: null, asc: null, other: null, votes: 0 };
    this.counters = new Map();                   // pid -> the last packet's continuity counter and payload
    this.lostBefore = false;                     // video packets were lost since the last unit
    this.packets = 0;
    this.lost = 0;                               // breaks in the counters
    this.rest = new Uint8Array(0);               // bytes of an unfinished packet
  }
  get audioConfig() { return this.audioState.config; }

  _finish(pid, out, next = null) {
    const p = this.pending.get(pid);
    this.pending.delete(pid);
    if (!p || !p.bytes) return;
    const pes = parsePes(concat(p.parts));
    if (pid === this.videoPid) {
      if (!pes || !pes.payload.length) { this.lostBefore = true; return; }
      out.video.push({ data: pes.payload.slice(), pts: pes.pts, dts: pes.dts, key: hasIdr(pes.payload), damaged: p.damaged || !begins(pes.payload), at: p.at, next });
    } else if (pid === this.audioPid && pes) {
      splitAdts(pes.payload, pes.pts, p.at, out.audio, this.audioState);
    }
  }

  _table(pid, payload) {                         // PAT or PMT, one section per packet
    const s = 1 + payload[0];
    if (s + 12 > payload.length) return;
    const tableId = payload[s];
    const end = s + 3 + (((payload[s + 1] & 0x0f) << 8) | payload[s + 2]);
    if (tableId !== (pid === 0 ? 0 : 2) || end > payload.length || end < s + 12 || !tableOk(payload, s, end)) return;
    if (pid === 0) {
      this.pmtPids.clear();
      for (let j = s + 8; j + 4 <= end - 4; j += 4) {
        if (payload[j] || payload[j + 1]) this.pmtPids.add(((payload[j + 2] & 0x1f) << 8) | payload[j + 3]);
      }
      return;
    }
    if (this.program !== pid && this.pmtPids.has(this.program) && this.videoPid >= 0) return;   // another program
    let video = -1, audio = -1;
    for (let j = s + 12 + (((payload[s + 10] & 0x0f) << 8) | payload[s + 11]); j + 5 <= end - 4;) {
      const esPid = ((payload[j + 1] & 0x1f) << 8) | payload[j + 2];
      if (payload[j] === 0x1b && video < 0) video = esPid;
      if (payload[j] === 0x0f && audio < 0) audio = esPid;
      j += 5 + (((payload[j + 3] & 0x0f) << 8) | payload[j + 4]);
    }
    if (video < 0 && this.videoPid >= 0) return;
    for (const old of [this.videoPid, this.audioPid]) if (old !== video && old !== audio) { this.pending.delete(old); this.counters.delete(old); }
    this.program = pid; this.videoPid = video; this.audioPid = audio;
  }

  push(chunk) {
    const out = { video: [], audio: [] };
    const bytes = this.rest.length ? concat([this.rest, chunk]) : chunk;
    // packet starts: 0x47 every 188 bytes; after junk, one that two others follow in their places
    let i = 0;
    let synced = this.synced !== false;
    while (i + 188 <= bytes.length) {
      if (bytes[i] !== 0x47) { i++; synced = false; continue; }
      if (i + 188 < bytes.length && bytes[i + 188] !== 0x47) { i++; synced = false; continue; }   // not whole
      if (!synced) {
        if (i + 376 >= bytes.length) break;      // not known yet
        if (bytes[i + 376] !== 0x47) { i++; continue; }
        synced = true;
      }
      const b1 = bytes[i + 1], b3 = bytes[i + 3];
      const pid = ((b1 & 0x1f) << 8) | bytes[i + 2];
      const pusi = (b1 & 0x40) !== 0;
      const afc = (b3 >> 4) & 3;
      let p = i + 4;
      if (afc & 2) p += 1 + bytes[i + 4];
      const start = i, end = i + 188;
      i = end;
      this.packets++;
      if (b1 & 0x80 || !(afc & 1) || p >= end) continue;   // the sender says it is damaged, or it is empty
      const payload = bytes.subarray(p, end);
      if (pid === 0 || this.pmtPids.has(pid)) {
        if (pusi) this._table(pid, payload);
        continue;
      }
      if (pid !== this.videoPid && pid !== this.audioPid) continue;
      // the counter goes up by one per packet; a repeated packet has the same one, once
      const cc = b3 & 15, last = this.counters.get(pid);
      const announced = afc & 2 && bytes[start + 4] > 0 && bytes[start + 5] & 0x80;
      const own = payload.slice();
      this.counters.set(pid, { cc, own });
      if (last !== undefined && !announced && cc !== ((last.cc + 1) & 15)) {
        if (cc === last.cc && own.length === last.own.length && own.every((x, k) => x === last.own[k])) continue;
        this.lost++;
        const open = this.pending.get(pid);
        if (open) open.damaged = true;
        if (pid === this.videoPid) this.lostBefore = true;
      }
      if (pusi) {
        this._finish(pid, out, ptsOf(own));
        const first = pid === this.videoPid && this.lostBefore;
        if (pid === this.videoPid) this.lostBefore = false;
        this.pending.set(pid, { parts: [], bytes: 0, damaged: first, at: this.packets });
      }
      const open = this.pending.get(pid);
      if (!open) continue;
      if (open.bytes > MAX_PES) { this.pending.delete(pid); if (pid === this.videoPid) this.lostBefore = true; continue; }
      open.parts.push(own);
      open.bytes += own.length;
    }
    this.synced = synced;
    this.rest = bytes.slice(i);
    return out;
  }

  flush() {
    const out = { video: [], audio: [] };
    for (const pid of [...this.pending.keys()]) this._finish(pid, out);
    this.rest = new Uint8Array(0);
    return out;
  }
}

export function demuxTS(bytes) {
  const d = new TSDemuxer();
  const a = d.push(bytes), b = d.flush();
  return { video: a.video.concat(b.video), audio: a.audio.concat(b.audio), audioConfig: d.audioConfig,
           videoPid: d.videoPid, audioPid: d.audioPid };
}

// packets of 188 bytes near the start, also when the first bytes are damaged or missing
export function isTS(bytes) {
  for (let o = 0; o < 188; o++) {
    let n = 0;
    for (let k = 0; k < 12; k++) if (bytes[o + 188 * k] === 0x47) n++;
    if (n >= Math.min(8, Math.max(2, Math.floor((bytes.length - o) / 188)))) return true;
  }
  return false;
}
