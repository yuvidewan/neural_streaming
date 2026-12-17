// MPEG-TS demuxer for the player (docs/PLAN_hybrid.md, R19: timestamps come from the container;
// R20: fuzzed, it must never throw). Reads the PAT and PMT, the first H.264 stream (type 0x1B)
// and the first AAC stream in ADTS (type 0x0F), reassembles their PES packets and returns
//   video: [{ data: Uint8Array (one access unit, Annex B, as muxed), pts, dts, key }]
//   audio: [{ data: Uint8Array (one raw AAC frame, ADTS header removed), pts }]
//   audioConfig: { sampleRate, channels, objectType, description (AudioSpecificConfig) } | null
// Timestamps are in 90 kHz ticks (33-bit, as Numbers). Malformed packets are skipped.

const SAMPLE_RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

function readPts(b, i) {
  // 5 bytes: 3 bits, marker, 15 bits, marker, 15 bits, marker
  return (((b[i] >> 1) & 0x07) * 1073741824) + (b[i + 1] << 22 >>> 0) + ((b[i + 2] >> 1) << 15)
    + (b[i + 3] << 7) + (b[i + 4] >> 1);
}

function concat(parts) {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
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

function hasIdr(au) {
  for (let i = 0; i + 3 < au.length; i++) {
    if (au[i] === 0 && au[i + 1] === 0 && au[i + 2] === 1 && (au[i + 3] & 0x1f) === 5) return true;
  }
  return false;
}

// ADTS frames -> raw AAC frames with their timestamps; the configuration of the first frame
function splitAdts(payload, pts, out, state) {
  let i = 0;
  let k = 0;
  while (i + 7 <= payload.length) {
    if (payload[i] !== 0xff || (payload[i + 1] & 0xf0) !== 0xf0) { i++; continue; }
    const protectionAbsent = payload[i + 1] & 1;
    const objectType = (payload[i + 2] >> 6) + 1;
    const sfIndex = (payload[i + 2] >> 2) & 0x0f;
    const channels = ((payload[i + 2] & 1) << 2) | (payload[i + 3] >> 6);
    const frameLen = ((payload[i + 3] & 3) << 11) | (payload[i + 4] << 3) | (payload[i + 5] >> 5);
    const headerLen = protectionAbsent ? 7 : 9;
    if (sfIndex >= SAMPLE_RATES.length || frameLen < headerLen || i + frameLen > payload.length) break;
    const sampleRate = SAMPLE_RATES[sfIndex];
    if (!state.config) {
      const asc = (objectType << 11) | (sfIndex << 7) | (channels << 3);
      state.config = { sampleRate, channels, objectType, description: Uint8Array.from([asc >> 8, asc & 0xff]) };
    }
    const framePts = pts === null ? null : pts + Math.round(k * 1024 * 90000 / sampleRate);
    out.push({ data: payload.slice(i + headerLen, i + frameLen), pts: framePts });
    i += frameLen;
    k++;
  }
}

// Incremental: push(chunk) takes any slice of the stream and returns the access units and audio
// frames completed so far ({ video, audio }); a video access unit is complete when the next PES
// on its stream starts (one frame later in a live stream); flush() returns the rest.
export class TSDemuxer {
  constructor() {
    this.pmtPids = new Set();
    this.videoPid = -1; this.audioPid = -1;
    this.pending = new Map();                    // pid -> [payload chunks] of the PES being built
    this.audioState = { config: null };
    this.rest = new Uint8Array(0);               // bytes of an unfinished packet
  }
  get audioConfig() { return this.audioState.config; }

  _finish(pid, out) {
    const parts = this.pending.get(pid);
    this.pending.delete(pid);
    if (!parts || !parts.length) return;
    const pes = parsePes(concat(parts));
    if (!pes) return;
    if (pid === this.videoPid) {
      if (pes.payload.length) out.video.push({ data: pes.payload.slice(), pts: pes.pts, dts: pes.dts, key: hasIdr(pes.payload) });
    } else if (pid === this.audioPid) {
      splitAdts(pes.payload, pes.pts, out.audio, this.audioState);
    }
  }

  push(chunk) {
    const out = { video: [], audio: [] };
    const bytes = this.rest.length ? concat([this.rest, chunk]) : chunk;
    // packet starts: 0x47 every 188 bytes (resynchronised after junk)
    let i = 0;
    while (i + 188 <= bytes.length) {
      if (bytes[i] !== 0x47) { i++; continue; }
      const b1 = bytes[i + 1], b2 = bytes[i + 2], b3 = bytes[i + 3];
      const pid = ((b1 & 0x1f) << 8) | b2;
      const pusi = (b1 & 0x40) !== 0;
      const afc = (b3 >> 4) & 3;
      let p = i + 4;
      if (afc & 2) p += 1 + bytes[i + 4];
      const end = i + 188;
      i = end;
      if (!(afc & 1) || p >= end) continue;
      const payload = bytes.subarray(p, end);
      if (pid === 0 || this.pmtPids.has(pid)) {   // PSI: PAT or PMT, one section per packet
        if (!pusi) continue;
        const ptr = payload[0];
        const s = 1 + ptr;
        if (s + 3 > payload.length) continue;
        const tableId = payload[s];
        const sectionLen = ((payload[s + 1] & 0x0f) << 8) | payload[s + 2];
        const secEnd = Math.min(s + 3 + sectionLen - 4, payload.length);   // without the CRC
        if (pid === 0 && tableId === 0) {
          for (let j = s + 8; j + 4 <= secEnd; j += 4) {
            const program = (payload[j] << 8) | payload[j + 1];
            if (program !== 0) this.pmtPids.add(((payload[j + 2] & 0x1f) << 8) | payload[j + 3]);
          }
        } else if (tableId === 2) {
          if (s + 12 > payload.length) continue;
          const infoLen = ((payload[s + 10] & 0x0f) << 8) | payload[s + 11];
          for (let j = s + 12 + infoLen; j + 5 <= secEnd;) {
            const type = payload[j];
            const esPid = ((payload[j + 1] & 0x1f) << 8) | payload[j + 2];
            const esLen = ((payload[j + 3] & 0x0f) << 8) | payload[j + 4];
            if (type === 0x1b && this.videoPid < 0) this.videoPid = esPid;
            if (type === 0x0f && this.audioPid < 0) this.audioPid = esPid;
            j += 5 + esLen;
          }
        }
        continue;
      }
      if (pid !== this.videoPid && pid !== this.audioPid) continue;
      if (pusi) this._finish(pid, out);
      if (!this.pending.has(pid)) { if (!pusi) continue; this.pending.set(pid, []); }
      this.pending.get(pid).push(payload.slice());
    }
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

export function isTS(bytes) {
  return bytes.length >= 376 && bytes[0] === 0x47 && bytes[188] === 0x47;
}
