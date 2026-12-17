// The web player (docs/PLAN_hybrid.md, "What gets built: Receiver"; R12, R18, R22).
//
//   player.html?stream=/scratch/x.264[&models=models.json][&fps=30][&delay=3][&decoder=probe]
//              [&seconds=60][&mode=play|verify][&name=N]
//
// The browser decodes the H.264 stream (WebCodecs; at start-up it decodes the first 30 frames in
// hardware and in software and keeps the faster, decision 2b). Each access unit's side message
// (web/hybrid/sei.js) names the model version, the level and the CRC-32 of the decoded frame; a
// frame without one keeps the last level. The rule for what is shown, frame by frame:
//   - "trusted" is set at every access unit with a message: its decoded frame's CRC-32 equals
//     the message's and the version is one the player has (models.json); it stays until the next
//     message (R12: a frame whose decode differs from the sender's is never filtered, nor are the
//     frames after it until a message checks out again);
//   - trusted and level 0..14: the integer filter of that version at that level (WebGPU);
//   - otherwise (no message yet, level 15 "off", CRC mismatch, unknown version, no WebGPU): the
//     decoded frame itself.
// Frames are matched to their access units by timestamp, so decode and display order may differ.
// play: frames are shown at the stream's rate, a fixed `delay` frame times after they arrive (the
// H3 protocol: 100 ms at 30 frames/s), late frames counted. verify: every frame is filtered, read
// back and hashed (SHA-256 of the decoded and of the shown I420 frame), for
// scripts/hybrid_player_check.py. Results are POSTed to /result?name=N (web/hybrid/serve.py).

import { IntFilter, accessUnits, codecString } from "./filter.js";
import { readSide, LevelTracker, frameCrc, OFF } from "./sei.js";

const q = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const log = (s) => { $("log").textContent += s + "\n"; };
const status = (s) => { $("status").textContent = s; };

async function post(name, body) {
  await fetch(`/result?name=${encodeURIComponent(name)}`, { method: "POST", body: JSON.stringify(body) });
}

async function sha(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

function frameLayout(frame, planes, bytes) {
  const nv12 = frame.format === "NV12";
  if (!nv12 && frame.format !== "I420") throw new Error(`frame format ${frame.format}`);
  return { nv12, ystride: planes[0].stride, cstride: planes[1].stride, coff: planes[1].offset,
           voff: nv12 ? 0 : planes[2].offset, bytes };
}

async function readFrame(frame) {
  const buf = new Uint8Array(Math.ceil(frame.allocationSize() / 4) * 4);
  const planes = await frame.copyTo(buf);
  return { buf, planes };
}

function tightI420(buf, layout, w, h) {
  const out = new Uint8Array(w * h * 3 / 2);
  for (let y = 0; y < h; y++) out.set(buf.subarray(y * layout.ystride, y * layout.ystride + w), y * w);
  const cw = w / 2, ch = h / 2;
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    if (layout.nv12) {
      out[w * h + y * cw + x] = buf[layout.coff + y * layout.cstride + 2 * x];
      out[w * h + cw * ch + y * cw + x] = buf[layout.coff + y * layout.cstride + 2 * x + 1];
    } else {
      out[w * h + y * cw + x] = buf[layout.coff + y * layout.cstride + x];
      out[w * h + cw * ch + y * cw + x] = buf[layout.voff + y * layout.cstride + x];
    }
  }
  return out;
}

function makeDecoder(codec, onFrame, hw) {
  const decoder = new VideoDecoder({ output: onFrame, error: (e) => log(`decode error: ${e.message}`) });
  decoder.configure({ codec, hardwareAcceleration: hw, optimizeForLatency: true });
  return decoder;
}

// decision 2b: decode the first 30 frames both ways, each copied out as it comes (open frames
// stall a hardware decoder), keep the decoder with the shorter time per frame
async function probeDecoder(codec, units) {
  const times = {};
  const n = Math.min(30, units.length);
  for (const hw of ["prefer-hardware", "prefer-software"]) {
    const queue = [];
    const decoder = makeDecoder(codec, (f) => queue.push(f), hw);
    let i = 0, done = 0, flushed = false;
    const t0 = performance.now();
    while (done < n) {
      while (i < n && decoder.decodeQueueSize < 2 && queue.length < 2) {
        decoder.decode(new EncodedVideoChunk({ type: units[i].key ? "key" : "delta", timestamp: i, data: units[i].data }));
        i++;
      }
      if (i === n && !flushed) { flushed = true; decoder.flush().catch(() => {}); }
      if (!queue.length) { await new Promise((r) => setTimeout(r, 1)); continue; }
      const f = queue.shift();
      await readFrame(f);
      f.close();
      done++;
    }
    times[hw] = (performance.now() - t0) / n;
    decoder.close();
  }
  return { pick: times["prefer-software"] < times["prefer-hardware"] ? "prefer-software" : "prefer-hardware", times };
}

// The models the player keeps (R22): version -> IntFilter, created when first needed
class Models {
  constructor(device, table) { this.device = device; this.table = table; this.cache = new Map(); }
  has(version) { return this.table && String(version) in this.table; }
  async get(version) {
    if (!this.cache.has(version)) this.cache.set(version, await IntFilter.create(this.device, this.table[String(version)].folder));
    return this.cache.get(version);
  }
  async any() {            // for the plain picture ("off" path): any model will do
    const v = this.cache.size ? this.cache.keys().next().value : Number(Object.keys(this.table)[0]);
    return this.get(v);
  }
}

async function main() {
  const mode = q.get("mode") || "play";
  const name = q.get("name") || mode;
  const bytes = new Uint8Array(await (await fetch(q.get("stream"))).arrayBuffer());
  const codec = codecString(bytes);
  const units = accessUnits(bytes);
  // the side messages, in decode order: each access unit's own message and the tracked one
  const tracker = new LevelTracker();
  const info = units.map((u) => { const own = readSide(u.data); return { own, tracked: tracker.next(own) }; });
  const table = (await (await fetch(q.get("models") || "models.json")).json()).versions;
  const results = { mode, codec, units: units.length, messages: info.filter((x) => x.own).length,
                    user_agent: navigator.userAgent, frames: [] };
  let device = null, gpu = null;
  if (navigator.gpu && navigator.gpu.wgslLanguageFeatures.has("packed_4x8_integer_dot_product")) {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: q.get("power") || "high-performance" });
    device = await adapter.requestDevice();
    device.addEventListener("uncapturederror", (e) => log(`GPU error: ${e.error.message}`));
    const ai = adapter.info || {};
    gpu = { vendor: ai.vendor, architecture: ai.architecture };
  }
  results.gpu = gpu;
  const models = device ? new Models(device, table) : null;
  const decoderRule = q.get("decoder") || "probe";
  const probe = decoderRule === "probe" ? await probeDecoder(codec, units) : null;
  const hw = probe ? probe.pick : decoderRule === "software" ? "prefer-software" : "prefer-hardware";
  results.decoder = probe ? { rule: "probe", ...probe } : { rule: "fixed", hw };
  const ready = [];
  const decoder = makeDecoder(codec, (f) => ready.push(f), hw);
  const fps = Number(q.get("fps") || 30);
  const total = mode === "verify" ? units.length : Math.round(Number(q.get("seconds") || 60) * fps);
  let next = 0, flushed = false;
  const feed = () => {
    while (decoder.decodeQueueSize < 4 && ready.length < 6 && next < total) {
      const k = next % units.length;
      const u = units[k];
      decoder.decode(new EncodedVideoChunk({ type: u.key ? "key" : "delta", timestamp: next, data: u.data }));
      next++;
    }
    if (next === total && !flushed) { flushed = true; decoder.flush().catch(() => {}); }
  };
  const waitFrame = async () => {
    for (;;) { feed(); if (ready.length) return ready.shift(); await new Promise((r) => setTimeout(r, 1)); }
  };
  const canvas = $("view");
  const ctx = device ? canvas.getContext("webgpu") : canvas.getContext("2d");
  const format = device ? navigator.gpu.getPreferredCanvasFormat() : null;
  let configured = false;
  const drawers = new Map();
  let trusted = false;
  let readback = null;
  const counts = { filtered: 0, plain: 0, crc_mismatch: 0, unknown_version: 0, late: 0 };
  // one frame: what to show, and (verify) the hashes
  const show = async (frame) => {
    const t = frame.timestamp;
    const k = t % units.length;
    const W = frame.displayWidth, H = frame.displayHeight;
    if (!configured) {
      canvas.width = W; canvas.height = H;
      if (device) ctx.configure({ device, format, alphaMode: "opaque" });
      configured = true;
    }
    const { own, tracked } = info[k];
    const { buf, planes } = await readFrame(frame);
    const layout = frameLayout(frame, planes, buf.byteLength);
    if (k === 0) trusted = false;                       // a loop restarts the stream
    let crcOk = null;
    if (own) {
      crcOk = frameCrc(buf, layout, W, H) === own.crc;
      if (!crcOk) counts.crc_mismatch++;
      const known = models && models.has(own.version);
      if (!known) counts.unknown_version++;
      trusted = crcOk && known;
    }
    const filterOn = !!(device && trusted && tracked && tracked.level !== OFF);
    const row = { i: t, version: tracked ? tracked.version : null, level: tracked ? tracked.level : null,
                  message: !!own, crc_ok: crcOk, shown: filterOn ? "filter" : "plain" };
    if (!device) {                                      // no WebGPU: the plain picture
      if (mode === "play") ctx.drawImage(frame, 0, 0);
      frame.close();
      counts.plain++;
      return { row, done: Promise.resolve(performance.now()) };
    }
    frame.close();
    const f = filterOn ? await models.get(tracked.version) : await models.any();
    f.setFrame(W, H, layout);
    if (filterOn) f.setLevel(tracked.level);
    device.queue.writeBuffer(f.pix, 0, buf);
    const enc = device.createCommandEncoder();
    f.encode(enc, { off: !filterOn });
    if (mode === "play") {
      if (!drawers.has(f)) drawers.set(f, f.drawer(ctx, format));
      drawers.get(f)(enc);
    } else {
      if (!readback || readback.size !== f.outBytes) {
        readback = device.createBuffer({ size: f.outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      enc.copyBufferToBuffer(f.out, 0, readback, 0, f.outBytes);
    }
    device.queue.submit([enc.finish()]);
    counts[filterOn ? "filtered" : "plain"]++;
    if (mode === "verify") {
      await readback.mapAsync(GPUMapMode.READ);
      const out = new Uint8Array(readback.getMappedRange().slice(0));
      readback.unmap();
      row.in = await sha(tightI420(buf, layout, W, H));
      row.out = await sha(out);
    }
    return { row, done: device.queue.onSubmittedWorkDone().then(() => performance.now()) };
  };
  status(`${mode}: ${units.length} access units, ${results.messages} side messages, ${gpu ? gpu.vendor + " " + gpu.architecture : "no WebGPU"}`);
  if (mode === "verify") {
    for (let i = 0; i < total; i++) {
      const { row, done } = await show(await waitFrame());
      await done;
      results.frames.push(row);
    }
  } else {
    // shown `delay` frame times after arrival, at most 2 frames in flight (the H3 protocol).
    // Warm-up first, as the H3 bench does: the models the stream names are loaded, and 10 frames
    // go through untimed (shader compilation would otherwise make the first frame ~1 s late and
    // every frame after it behind the clock)
    const delay = Number(q.get("delay") || 3), period = 1000 / fps;
    if (models) {
      for (const v of new Set(info.filter((x) => x.own && models.has(x.own.version)).map((x) => x.own.version))) await models.get(v);
    }
    for (let i = 0; i < 10 && i < total; i++) await (await show(await waitFrame())).done;
    const warm = Math.min(10, total);
    results.warmup_frames = warm;
    const inflight = [];
    results.visible_at_start = document.visibilityState === "visible";
    results.hidden_during_run = false;
    document.addEventListener("visibilitychange", () => { if (document.visibilityState !== "visible") results.hidden_during_run = true; });
    const t0 = performance.now();
    for (let i = 0; i < total - warm; i++) {
      const slot = t0 + i * period;
      const wait = slot - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      const { row, done } = await show(await waitFrame());
      inflight.push({ slot, done });
      if (i < 2000) results.frames.push(row);
      while (inflight.length >= 2) { const x = inflight.shift(); if ((await x.done) > x.slot + delay * period) counts.late++; }
    }
    while (inflight.length) { const x = inflight.shift(); if ((await x.done) > x.slot + delay * period) counts.late++; }
    results.elapsed_s = (performance.now() - t0) / 1000;
    results.fps = fps; results.delay_frames = delay;
  }
  decoder.close();
  results.counts = counts;
  log(JSON.stringify({ ...results, frames: results.frames.length }, null, 1));
  await post(name, results);
  status(`done: ${counts.filtered} filtered, ${counts.plain} plain, ${counts.crc_mismatch} CRC mismatches, ${counts.late} late`);
}

main().catch((e) => { status(`failed: ${e.message}`); log(e.stack); post(q.get("name") || "player_error", { error: String(e), stack: e.stack }); });
