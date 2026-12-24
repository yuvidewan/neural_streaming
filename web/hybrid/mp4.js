// MP4 reader for the player (docs/PLAN_hybrid.md, "MP4 files"; R19: the times come from the container,
// R20: it must never throw). Reads a whole file, with its index (moov) in front or at the end, or
// fragmented (moof), and returns
//   video: [{ data: Uint8Array (one access unit, Annex B), pts, key, hidden, damaged, at, size }] in decode
//     order; `at`, `size`: its place in the file, for the tests
//   audio: [{ data: Uint8Array (one raw AAC frame), pts, config, hidden }]; config as in ts.js
//   soundFrom: where the sound that is to be heard starts (an AAC encoder's first frame lies before it; it
//     is decoded, because the next one needs it)
//   why (no video: what is wrong), note (why there is no sound), counts
// Times are in 90 kHz ticks from the movie's start. `hidden`: the picture lies outside the file's edit
// list (a cut made without encoding again): it must be decoded, not shown. A picture is a key picture
// if it is an IDR picture; parameter sets that are only in the index are put in front of it. Every
// size, count and position is checked against the file before it is used: together the samples are never
// longer than the file. A damaged time does not stop the video: see `steady`.

const RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
const SECOND = 90000;

class Bytes {                                        // reading outside gives 0
  constructor(b) { this.b = b; this.length = b.length; }
  u8(i) { return i < this.length ? this.b[i] : 0; }
  u16(i) { return (this.u8(i) << 8) | this.u8(i + 1); }
  u32(i) { return ((this.u8(i) << 24) | (this.u8(i + 1) << 16) | (this.u8(i + 2) << 8) | this.u8(i + 3)) >>> 0; }
  i32(i) { return this.u32(i) | 0; }
  u64(i) { return this.u32(i) * 4294967296 + this.u32(i + 4); }
  i64(i) { return this.i32(i) * 4294967296 + this.u32(i + 4); }
  type(i) { return String.fromCharCode(this.u8(i), this.u8(i + 1), this.u8(i + 2), this.u8(i + 3)); }
}

// the box at i, or null: { type, at, start, end (of its content, inside `to`), next (as it says itself) }
function boxAt(v, i, to) {
  if (i + 8 > to) return null;
  let size = v.u32(i), head = 8;
  if (size === 1) { if (i + 16 > to) return null; size = v.u64(i + 8); head = 16; } else if (size === 0) size = to - i;
  if (size < head) return null;
  return { type: v.type(i + 4), at: i, start: i + head, end: Math.min(to, i + size), next: i + size };
}
function inside(v, box, skip = 0) {
  const out = [];
  for (let i = box.start + skip, x = boxAt(v, i, box.end); x; i = x.next, x = boxAt(v, i, box.end)) out.push(x);
  return out;
}
const child = (v, box, type, skip = 0) => (box ? inside(v, box, skip).find((x) => x.type === type) || null : null);

const TOP = new Set(["ftyp", "moov", "moof", "mdat", "free", "skip", "wide", "styp", "sidx", "ssix", "mfra", "emsg", "prft", "meta", "udta", "uuid", "pnot", "PICT", "pdin"]);
const FIRST = { moov: ["mvhd", "trak", "iods", "udta", "mvex", "pssh"], moof: ["mfhd", "traf"] };
const real = (v, i, type) => { const x = boxAt(v, i, v.length), y = x && x.type === type && boxAt(v, x.start, x.end); return !!y && FIRST[type].includes(y.type); };

// the next index box from i on, wherever it is (after a damaged size)
function search(v, from) {
  const b = v.b;
  for (let i = Math.max(4, from + 4); i + 4 <= b.length; i++) {
    if (b[i] !== 0x6d || b[i + 1] !== 0x6f || b[i + 2] !== 0x6f) continue;           // "moo"
    if (b[i + 3] === 0x76 && real(v, i - 4, "moov")) return i - 4;
    if (b[i + 3] === 0x66 && real(v, i - 4, "moof")) return i - 4;
  }
  return -1;
}

function topLevel(v) {
  const out = [];
  for (let i = 0; i >= 0 && i + 8 <= v.length;) {
    const x = boxAt(v, i, v.length);
    if (x && TOP.has(x.type) && x.next <= v.length) { out.push(x); i = x.next; continue; }
    if (x && (x.type === "moov" || x.type === "moof")) out.push(x);                  // cut short: what there is of it
    i = search(v, i + 1);
  }
  return out;
}

export function isMP4(bytes) {
  const v = new Bytes(bytes);
  if (TOP.has(v.type(4)) && v.type(4) !== "PICT") return true;
  for (let i = 0; i < 64; i++) if (v.type(i) === "ftyp") return true;
  return search(v, 0) >= 0;
}

function parameterSets(v, box) {                     // avcC
  if (!box || v.u8(box.start) !== 1 || box.end - box.start < 7) return null;
  const sets = [];
  let i = box.start + 5;
  for (const mask of [31, 255]) {
    const n = v.u8(i++) & mask;
    for (let k = 0; k < n; k++) {
      const size = v.u16(i);
      if (size === 0 || i + 2 + size > box.end) return { length: (v.u8(box.start + 4) & 3) + 1, sets };
      sets.push(v.b.subarray(i + 2, i + 2 + size));
      i += 2 + size;
    }
  }
  return { length: (v.u8(box.start + 4) & 3) + 1, sets };
}

// AudioSpecificConfig out of the descriptors of an esds box -> { config } or { other: what it is instead }
function soundConfig(v, box, channels) {
  let i = box.start + 4;
  const descriptor = () => {
    const tag = v.u8(i++);
    let size = 0;
    for (let k = 0; k < 4; k++) { const c = v.u8(i++); size = size * 128 + (c & 127); if (!(c & 128)) break; }
    return { tag, end: Math.min(box.end, i + size) };
  };
  while (i < box.end) {
    const d = descriptor();
    if (d.tag === 3) {
      const flags = v.u8(i + 2);
      i += 3 + (flags & 0x80 ? 2 : 0) + (flags & 0x40 ? 1 + v.u8(i + 3 + (flags & 0x80 ? 2 : 0)) : 0) + (flags & 0x20 ? 2 : 0);
    } else if (d.tag === 4) {
      const kind = v.u8(i);
      if (kind === 0x69 || kind === 0x6b) return { other: "MP3" };
      if (kind !== 0x40 && !(kind >= 0x66 && kind <= 0x68)) return { other: `of type 0x${kind.toString(16)}` };
      i += 13;
    } else if (d.tag === 5) {
      const bytes = v.b.slice(i, d.end);
      let at = 0;
      const bits = (n) => { let x = 0; for (; n > 0; n--, at++) x = x * 2 + (((bytes[at >> 3] || 0) >> (7 - (at & 7))) & 1); return x; };
      const object = () => { const x = bits(5); return x === 31 ? 32 + bits(6) : x; };
      const rate = () => { const x = bits(4); return x === 15 ? bits(24) : RATES[x] || 0; };
      const objectType = object(), sampleRate = rate(), layout = bits(4);
      if (bytes.length < 2 || !(sampleRate >= 7350 && sampleRate <= 96000)) return { other: "damaged" };
      return { config: { sampleRate, channels: layout === 7 ? 8 : layout || channels || 2, objectType, description: bytes } };
    } else i = d.end;
  }
  return { other: "damaged" };
}

// What a track holds: its sample descriptions, by number
function descriptions(v, stsd, kind) {
  return inside(v, stsd, 8).map((x) => {
    if (kind === "video") {
      if (x.type !== "avc1" && x.type !== "avc3") return { other: x.type };
      const sets = parameterSets(v, child(v, x, "avcC", 78));
      return sets ? { sets } : { other: "damaged" };
    }
    if (x.type !== "mp4a") return { other: x.type };
    const version = v.u16(x.start + 8), skip = 28 + (version === 1 ? 16 : version === 2 ? 36 : 0);
    const esds = child(v, x, "esds", skip) || child(v, child(v, x, "wave", skip), "esds");
    return esds ? soundConfig(v, esds, v.u16(x.start + 16)) : { other: "damaged" };
  });
}

// The samples of a track as a plain index lists them: f(at, size, time, offset, description), times in the
// track's own units. f returns false to stop.
function listed(v, stbl, f) {
  const box = (t) => child(v, stbl, t);
  const stsz = box("stsz") || box("stz2"), stsc = box("stsc"), stco = box("stco") || box("co64"), stts = box("stts"), ctts = box("ctts");
  if (!stsz || !stsc || !stco || !stts) return;
  const rows = (x, bytes) => Math.min(v.u32(x.start + 4), Math.floor((x.end - x.start - 8) / bytes));
  const small = stsz.type === "stz2", same = small ? 0 : v.u32(stsz.start + 4), bits = small ? v.u8(stsz.start + 7) : 32;
  if (![4, 8, 16, 32].includes(bits)) return;
  const count = Math.min(v.u32(stsz.start + 8), same ? Math.floor(v.length / same) : Math.floor((stsz.end - stsz.start - 12) * 8 / bits));
  const sizeOf = (n) => {
    const i = stsz.start + 12;
    if (same) return same;
    return bits === 32 ? v.u32(i + 4 * n) : bits === 16 ? v.u16(i + 2 * n) : bits === 8 ? v.u8(i + n) : (v.u8(i + (n >> 1)) >> (n & 1 ? 0 : 4)) & 15;
  };
  const runs = (x) => {                              // (count, value) pairs, one value at a time; the last one stays
    const n = x ? rows(x, 8) : 0;
    let k = 0, left = 0, value = 0;
    return () => {
      while (left === 0 && k < n) { left = v.u32(x.start + 8 + 8 * k); value = v.u32(x.start + 12 + 8 * k); k++; }
      if (left > 0) left--;
      return value;
    };
  };
  const step = runs(stts), offset = runs(ctts), wide = stco.type === "co64", chunks = rows(stco, wide ? 8 : 4), groups = rows(stsc, 12);
  let n = 0, time = 0, g = 0;
  for (let c = 1; c <= chunks && n < count; c++) {
    while (g + 1 < groups && v.u32(stsc.start + 8 + 12 * (g + 1)) <= c) g++;
    const each = v.u32(stsc.start + 12 + 12 * g), description = v.u32(stsc.start + 16 + 12 * g);
    let at = wide ? v.u64(stco.start + 8 + 8 * (c - 1)) : v.u32(stco.start + 8 + 4 * (c - 1));
    for (let k = 0; k < each && n < count; k++, n++) {
      const size = sizeOf(n);
      if (f(at, size, time, offset() | 0, description, 0) === false) return;
      at += size;
      time += step();
    }
  }
}

// ... and as the fragments list them. agreed(time): a fragment starts where the one before it ends
function fragments(v, moofs, id, defaults, f, agreed) {
  let time = 0, piece = 0;
  for (const moof of moofs) {
    let last = moof.at;                              // where the data of the track before ended
    for (const traf of inside(v, moof)) {
      if (traf.type !== "traf") continue;
      const tfhd = child(v, traf, "tfhd");
      if (!tfhd) continue;
      const flags = v.u32(tfhd.start) & 0xffffff;
      let i = tfhd.start + 8;
      const field = (bit, bytes, other) => { if (!(flags & bit)) return other; const x = bytes === 8 ? v.u64(i) : v.u32(i); i += bytes; return x; };
      const base = field(1, 8, flags & 0x20000 ? moof.at : last), description = field(2, 4, defaults.description);
      const length = field(8, 4, defaults.length), size = field(16, 4, defaults.size);
      const mine = v.u32(tfhd.start + 4) === id, tfdt = child(v, traf, "tfdt");
      if (mine && tfdt) {
        const t = v.u8(tfdt.start) === 1 ? v.u64(tfdt.start + 4) : v.u32(tfdt.start + 4);
        if (piece > 0 && Math.abs(t - time) < defaults.second) agreed(t);
        time = t;
      }
      if (mine) piece++;
      let at = base;
      for (const trun of inside(v, traf)) {
        if (trun.type !== "trun") continue;
        const has = v.u32(trun.start) & 0xffffff;
        let j = trun.start + 8;
        if (has & 1) { at = base + v.i32(j); j += 4; }
        if (has & 4) j += 4;
        const row = 4 * [0x100, 0x200, 0x400, 0x800].filter((x) => has & x).length;
        const count = row ? Math.min(v.u32(trun.start + 4), Math.floor((trun.end - j) / row)) : Math.min(v.u32(trun.start + 4), size ? Math.floor(v.length / size) : 0);
        if (!row && !mine) { at += count * size; continue; }
        for (let k = 0; k < count; k++) {
          const own = (bit, other) => { if (!(has & bit)) return other; const x = v.u32(j); j += 4; return x; };
          const d = own(0x100, length), s = own(0x200, size);
          own(0x400, 0);
          const offset = own(0x800, 0) | 0;
          if (mine && f(at, s, time, offset, description, piece) === false) return;
          at += s;
          if (mine) time += d;
        }
      }
      last = at;
    }
  }
}

// The edit list as pieces of the track's own time: [{ from, to, at }], `at` in ticks of the movie
function edits(v, trak, scale, movieScale) {
  const elst = child(v, child(v, trak, "edts"), "elst"), out = [];
  if (!elst) return out;
  const wide = v.u8(elst.start) === 1, row = wide ? 20 : 12;
  const n = Math.min(v.u32(elst.start + 4), Math.floor((elst.end - elst.start - 8) / row));
  let at = 0;
  for (let k = 0; k < n; k++) {
    const i = elst.start + 8 + row * k, length = wide ? v.u64(i) : v.u32(i), from = wide ? v.i64(i + 8) : v.i32(i + 4);
    const endless = length === 0 && k === n - 1;
    if (from >= 0) out.push({ from, to: endless ? Infinity : from + length * scale / movieScale, at });
    at += length * SECOND / movieScale;
  }
  return out;
}
// where a sample belongs that starts at `t`; of sound that lasts `d` a part is enough at the very start
function place(list, t, d, scale) {
  if (!list.length) return { pts: t * SECOND / scale, hidden: false };
  for (const e of list) if (t < e.to && t + (e === list[0] ? d : 0) >= e.from + (d && t < e.from ? 1 : 0)) return { pts: e.at + (t - e.from) * SECOND / scale, hidden: false };
  const next = list.find((e) => e.from > t);
  if (next) return { pts: next.at + (next === list[0] ? (t - next.from) * SECOND / scale : 0), hidden: true };
  const e = list[list.length - 1];
  return { pts: e.at + (t - e.from) * SECOND / scale, hidden: true };
}

// One access unit: lengths replaced by start codes, parameter sets in front of an IDR picture without them
function annexB(b, at, size, { length, sets }) {
  const end = at + size, nals = [];
  let damaged = false, total = 0, key = false, own = 0;
  for (let i = at; i < end;) {
    let n = 0;
    for (let k = 0; k < length; k++) n = n * 256 + (i + k < end ? b[i + k] : 0);
    i += length;
    if (i + n > end) { damaged = true; n = Math.max(0, end - i); }
    if (n > 0) {
      const type = b[i] & 31;
      if (type === 5) key = true;
      if (type === 7) own |= 1;
      if (type === 8) own |= 2;
      nals.push(b.subarray(i, i + n));
      total += n + 4;
    }
    i += n;
  }
  const grown = Math.max(0, total - size);            // by start codes in the place of shorter lengths
  let added = 0;
  if (key && own !== 3) {
    nals.splice(nals.length && (nals[0][0] & 31) === 9 ? 1 : 0, 0, ...sets);
    for (const s of sets) added += s.length + 4;
  }
  total += added;
  const data = new Uint8Array(total);
  let o = 0;
  for (const n of nals) { data[o + 3] = 1; data.set(n, o + 4); o += n.length + 4; }
  return { data, key, damaged, grown, added };
}

const NAMES = { hvc1: "H.265 (HEVC)", hev1: "H.265 (HEVC)", dvh1: "H.265 (Dolby Vision)", dvhe: "H.265 (Dolby Vision)", av01: "AV1", vp09: "VP9", vp08: "VP8",
                mp4v: "MPEG-4 Part 2", "jpeg": "a still picture", encv: "encrypted", "ac-3": "AC-3", "ec-3": "E-AC-3", Opus: "Opus", alac: "ALAC", fLaC: "FLAC", ".mp3": "MP3", enca: "encrypted" };
const nameOf = (x) => NAMES[x] || (/^[\x20-\x7e]{4}$/.test(x) ? `of the kind "${x}"` : x);

// Puts pictures right that a damaged number has moved: one placed behind later ones (more than 0.5 s, if
// the file reorders its pictures) goes in front of them, and a wait of over 10 s for the next picture
// that no second number confirms becomes the usual step. `until`: how far two of the file's numbers agree;
// `agreed`: how far the pictures' own fragments do, which count in one unit: if every step is over 10 s
// long, that unit may be what is damaged. Returns how many waits were shortened.
function steady(pictures, scale, reorders, until, agreed) {
  let least = Infinity;
  for (let i = pictures.length - 1; i >= 0; i--) {
    const u = pictures[i];
    if (u.time > least + (reorders ? scale / 2 : 0)) u.time = least;
    least = Math.min(least, u.time);
  }
  const order = pictures.slice().sort((a, b) => a.time - b.time), most = 10 * scale;
  const all = order.slice(1).map((u, i) => u.time - order[i].time).filter((d) => d > 0).sort((a, b) => a - b), steps = all.filter((d) => d <= most);
  const usual = steps.length ? steps[(steps.length - 1) >> 1] : scale / 30;
  if (all.length && all[(all.length - 1) >> 1] <= most) until = Math.max(until, agreed);
  let back = 0, before = null, shortened = 0;
  for (const u of order) {
    const time = u.time;
    if (before !== null && time - before > most && !(time <= until + scale)) { back += time - before - usual; shortened++; }
    before = time;
    u.time = time - back;
  }
  return shortened;
}

export function readMP4(bytes) {
  const v = new Bytes(bytes), top = topLevel(v), moofs = top.filter((x) => x.type === "moof");
  const out = { video: [], audio: [], soundFrom: -Infinity,
                why: null, note: null, counts: { missing_samples: 0, damaged_samples: 0, fragments: moofs.length, sets: 0, shortened_pauses: 0 } };
  const moov = top.find((x) => x.type === "moov");
  if (!moov) { out.why = "this MP4 file is incomplete: its index is missing"; return out; }
  const mvhd = child(v, moov, "mvhd"), header = (x, id) => {      // creation and change times before the fields are 4 or 8 bytes
    if (!x) return { scale: 0, length: 0, id: 0 };
    const wide = v.u8(x.start) === 1, i = x.start + (wide ? 20 : 12), j = i + (id ? 8 : 4), length = wide ? v.u64(j) : v.u32(j);
    return { scale: v.u32(i), id: v.u32(i), length: length >= (wide ? 2 ** 63 : 0xffffffff) ? 0 : length };
  };
  const movie = header(mvhd, false), movieScale = movie.scale || 1000, mvex = child(v, moov, "mvex");
  const mehd = child(v, mvex, "mehd");
  if (mehd) movie.length = v.u8(mehd.start) === 1 ? v.u64(mehd.start + 4) : v.u32(mehd.start + 4);
  const tracks = inside(v, moov).filter((x) => x.type === "trak").map((trak) => {
    const tkhd = child(v, trak, "tkhd"), mdia = child(v, trak, "mdia"), stbl = child(v, child(v, mdia, "minf"), "stbl");
    const hdlr = child(v, mdia, "hdlr"), media = header(child(v, mdia, "mdhd"), false), head = header(tkhd, true);
    const handler = hdlr ? v.type(hdlr.start + 8) : "", kind = handler === "vide" ? "video" : handler === "soun" ? "sound" : null;
    const stsd = child(v, stbl, "stsd"), scale = media.scale || SECOND;
    const list = kind && stsd ? descriptions(v, stsd, kind) : [];
    return { trak, stbl, kind, scale, media, head, list, enabled: tkhd ? (v.u8(tkhd.start + 3) & 1) === 1 : false,
             edits: edits(v, trak, scale, movieScale) };
  });
  let left = v.length, listings = 0;                 // no more bytes than the file has, whatever the index says
  const samples = (track, usable, take) => {
    const trex = inside(v, mvex || { start: 0, end: 0 }).find((x) => x.type === "trex" && v.u32(x.start + 4) === track.head.id);
    const defaults = { description: trex ? v.u32(trex.start + 8) : 1, length: trex ? v.u32(trex.start + 12) : 0, size: trex ? v.u32(trex.start + 16) : 0, second: track.scale };
    let gone = false, agreed = -Infinity;
    const f = (at, size, time, offset, description, piece) => {
      if (++listings > v.length) return false;
      if (size === 0) return true;
      const d = track.list[description - 1] || track.list[0];
      if (at + size > v.length) { out.counts.missing_samples++; gone = true; return true; }
      if (size > left) return false;
      left -= size;
      if (!usable(d)) return true;
      if (Math.abs(offset) > 10 * track.scale) offset = 0;                       // not real
      if (offset) track.offsets = true;
      take(at, size, time + offset, d, gone, piece);
      gone = false;
      return true;
    };
    if (track.stbl) listed(v, track.stbl, f);
    fragments(v, moofs, track.head.id, defaults, f, (t) => { agreed = Math.max(agreed, t); });
    return agreed;
  };
  const first = (kind, usable) => {                  // the first enabled track with something usable, or else any
    const some = tracks.filter((t) => t.kind === kind && t.list.some(usable));
    return some.find((t) => t.enabled) || some[0] || null;
  };
  const isH264 = (d) => !!(d && d.sets), isAAC = (d) => !!(d && d.config);

  const video = first("video", isH264);
  if (!video) {
    const other = tracks.filter((t) => t.kind === "video" && t.list.length).map((t) => t.list[0].other)[0];
    out.why = other === "encv" ? "the video in this file is encrypted" : other && other !== "damaged" ? `the video in this file is ${nameOf(other)}; this player plays H.264`
      : moov.next > v.length ? "this MP4 file is incomplete: its index is cut off" : other || !tracks.length ? "the index of this MP4 file is damaged" : tracks.some((t) => t.kind === "sound") ? "there is no video in this file, only sound" : "there is no video in this file";
    return out;
  }
  let usedEdits = video.edits;
  const take = (at, size, time, d, gone) => {
    const u = annexB(bytes, at, size, d.sets);
    if (u.damaged) out.counts.damaged_samples++;
    left -= u.grown;
    out.counts.sets += u.added;
    if (left < 0) return;
    if (u.data.length) out.video.push({ data: u.data, key: u.key, damaged: u.damaged || gone, time, at, size });
  };
  const agreed = samples(video, isH264, take);
  const sound = first("sound", isAAC);
  let soundAgreed = 0;
  if (sound) {
    const e = sound.edits;
    soundAgreed = samples(sound, isAAC, (at, size, time, d) => {
      const { pts, hidden } = place(e, time, 1024 * sound.scale / d.config.sampleRate, sound.scale);
      out.audio.push({ data: bytes.slice(at, at + size), config: d.config, pts: Math.round(pts), hidden });
    });
    if (e.length) out.soundFrom = Math.round(e[0].at);
  } else {
    const other = tracks.filter((t) => t.kind === "sound" && t.list.length).map((t) => t.list[0].other)[0];
    if (other) out.note = `no sound: the sound in this file is ${nameOf(other)}; this player plays AAC`;
  }

  // How long the pictures go on, by the file's own account. The track's length and one of the movie's (they
  // are counted in another unit) must both say so; in a fragmented file it is up to a fragment that starts
  // where the one before it ends, of the pictures or of the sound. One damaged number is never enough, nor
  // is a damaged unit.
  const last = video.edits[video.edits.length - 1], seconds = (x) => (movie.scale ? x / movie.scale * video.scale : 0);
  const others = [last ? last.from + seconds(video.head.length) - last.at * video.scale / SECOND : Math.max(seconds(video.head.length), seconds(movie.length)),
                  last && movie.scale && last.to < Infinity ? last.to : 0];
  const heard = soundAgreed > 0 ? place(sound.edits, soundAgreed, 0, sound.scale).pts * video.scale / SECOND : 0;
  const until = Math.max(Math.min(video.media.length, Math.max(...others)), heard);
  out.counts.shortened_pauses = steady(out.video, video.scale, !!video.offsets, until, agreed);
  const put = (u) => { const p = place(usedEdits, u.time, 0, video.scale); u.pts = p.pts; u.hidden = p.hidden; };
  out.video.forEach(put);
  if (out.video.length && out.video.every((u) => u.hidden)) { usedEdits = []; out.video.forEach(put); }     // a damaged list

  for (const u of out.video) { u.pts = Math.round(u.pts); delete u.time; }
  return out;
}
