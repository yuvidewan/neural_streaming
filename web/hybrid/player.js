// The web player (docs/PLAN_hybrid.md, "What gets built: Receiver"; R12, R18, R19, R20, R22).
//
//   player.html?stream=/scratch/x.ts|x.264[&models=models.json][&fps=30][&delay=3][&decoder=probe]
//              [&seconds=60][&mode=play|verify][&audio=0][&name=N]
//
// Input: MPEG-TS (web/hybrid/ts.js: H.264 + AAC, timestamps from the container, R19) or raw
// H.264 (Annex B; timestamps made from `fps`). The browser decodes the video (WebCodecs; at
// start-up it decodes the first 30 frames in hardware and in software and keeps the faster,
// decision 2b). Each access unit's side message (web/hybrid/sei.js) names the model version, the
// level and the CRC-32 of the decoded frame; a frame without one keeps the last level. What is
// shown, frame by frame:
//   - "trusted" is set at every access unit with a message: its decoded frame's CRC-32 equals
//     the message's and the version is one the player has (models.json); it stays until the next
//     message (R12);
//   - trusted and level 0..14: the integer filter of that version at that level (WebGPU);
//   - otherwise (no message yet, level 15 "off", CRC mismatch, unknown version, no WebGPU): the
//     decoded frame itself.
// Frames are matched to their access units by timestamp, so decode and display order may differ.
// play: a frame "arrives" at its PTS slot and is shown `delay` frame times later (100 ms at
// 30 frames/s, the H3 protocol): filtered frames wait in a ring of GPU buffers until then; a frame
// not ready by then is shown when ready and counted late. Audio (AAC) is decoded and scheduled on
// the audio clock for the same instants (PTS slot + delay), using the audio clock's output
// timestamps, so the delay the filter needs moves sound and picture together; the page measures
// how far each frame's draw is from its audio. verify: every frame is filtered, read back and
// hashed for scripts/hybrid_player_check.py. Results are POSTed to /result?name=N.

import { IntFilter, accessUnits, codecString } from "./filter.js";
import { readSide, LevelTracker, frameCrc, OFF } from "./sei.js";
import { demuxTS, isTS } from "./ts.js";

const q = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const log = (s) => { $("log").textContent += s + "\n"; };
const status = (s) => { $("status").textContent = s; };
const RING = 4;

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
  async any() {
    const v = this.cache.size ? this.cache.keys().next().value : Number(Object.keys(this.table)[0]);
    return this.get(v);
  }
}

// the stream: access units with 90 kHz timestamps, and the audio if any
function loadStream(bytes, fps) {
  if (isTS(bytes)) {
    const d = demuxTS(bytes);
    if (!d.video.length) throw new Error("no H.264 stream in the MPEG-TS");
    return { container: "mpegts", units: d.video.map((v) => ({ data: v.data, key: v.key, pts: v.pts })),
             audio: d.audio, audioConfig: d.audioConfig, codec: codecString(d.video[0].data) };
  }
  const units = accessUnits(bytes).map((u, i) => ({ ...u, pts: Math.round(i * 90000 / fps) }));
  return { container: "annexb", units, audio: [], audioConfig: null, codec: codecString(bytes) };
}

// decode the whole audio track to AudioBuffers [{ pts, buffer }] (WebCodecs AudioDecoder)
async function decodeAudio(ctx, audio, config) {
  const pending = [];
  const decoder = new AudioDecoder({
    output: (data) => {
      const buf = ctx.createBuffer(data.numberOfChannels, data.numberOfFrames, data.sampleRate);
      for (let c = 0; c < data.numberOfChannels; c++) {
        const plane = new Float32Array(data.numberOfFrames);
        data.copyTo(plane, { planeIndex: c, format: "f32-planar" });
        buf.copyToChannel(plane, c);
      }
      pending.push({ ts: data.timestamp, buffer: buf });
      data.close();
    },
    error: (e) => log(`audio decode error: ${e.message}`) });
  decoder.configure({ codec: "mp4a.40.2", sampleRate: config.sampleRate, numberOfChannels: config.channels,
                      description: config.description });
  for (const a of audio) {
    decoder.decode(new EncodedAudioChunk({ type: "key", timestamp: Math.round(a.pts * 1e6 / 90000), data: a.data }));
  }
  await decoder.flush();
  decoder.close();
  return pending.map((p) => ({ pts: Math.round(p.ts * 90000 / 1e6), buffer: p.buffer }));
}

async function startAudio(sampleRate) {
  const ctx = new AudioContext({ sampleRate, latencyHint: "interactive" });
  if (ctx.state !== "running") { try { await ctx.resume(); } catch (e) { /* needs a gesture */ } }
  if (ctx.state !== "running") {
    status("click the page to start (the browser needs a click before it plays sound)");
    await new Promise((r) => document.addEventListener("click", r, { once: true }));
    await ctx.resume();
  }
  // wait until the output clock runs, so getOutputTimestamp maps the two clocks
  for (let i = 0; i < 100 && !(ctx.getOutputTimestamp().performanceTime > 0); i++) await new Promise((r) => setTimeout(r, 10));
  return ctx;
}

async function main() {
  const mode = q.get("mode") || "play";
  const name = q.get("name") || mode;
  const fps = Number(q.get("fps") || 30);
  const bytes = new Uint8Array(await (await fetch(q.get("stream"))).arrayBuffer());
  const src = loadStream(bytes, fps);
  const units = src.units;
  const tracker = new LevelTracker();
  const info = units.map((u) => { const own = readSide(u.data); return { own, tracked: tracker.next(own) }; });
  const table = (await (await fetch(q.get("models") || "models.json")).json()).versions;
  const pts0 = units[0].pts;
  const tick = units.length > 1 ? (units[units.length - 1].pts - pts0) / (units.length - 1) : 90000 / fps;
  const span = units[units.length - 1].pts - pts0 + tick;          // one pass of the stream (90 kHz)
  const results = { mode, container: src.container, codec: src.codec, units: units.length,
                    messages: info.filter((x) => x.own).length, audio_frames: src.audio.length,
                    frame_ticks: tick, user_agent: navigator.userAgent, frames: [] };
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
  const probe = decoderRule === "probe" ? await probeDecoder(src.codec, units) : null;
  const hw = probe ? probe.pick : decoderRule === "software" ? "prefer-software" : "prefer-hardware";
  results.decoder = probe ? { rule: "probe", ...probe } : { rule: "fixed", hw };
  const ready = [];
  const decoder = makeDecoder(src.codec, (f) => ready.push(f), hw);
  const total = mode === "verify" ? units.length : Math.round(Number(q.get("seconds") || 60) * 90000 / tick);
  // presentation timestamp of the n-th frame sent (the stream loops in play mode)
  const ptsOf = (n) => units[n % units.length].pts - pts0 + Math.floor(n / units.length) * span;
  const byTs = new Map();                                          // chunk timestamp (us) -> n
  let next = 0, flushed = false;
  const feed = () => {
    while (decoder.decodeQueueSize < 4 && ready.length < 6 && next < total) {
      const u = units[next % units.length];
      const ts = Math.round(ptsOf(next) * 1e6 / 90000);
      byTs.set(ts, next);
      decoder.decode(new EncodedVideoChunk({ type: u.key ? "key" : "delta", timestamp: ts, data: u.data }));
      next++;
    }
    if (next === total && !flushed) { flushed = true; decoder.flush().catch(() => {}); }
  };
  const waitFrame = async () => {
    for (;;) { feed(); if (ready.length) return ready.shift(); await new Promise((r) => setTimeout(r, 1)); }
  };
  const canvas = $("view");
  const ctx2d = device ? null : canvas.getContext("2d");
  const ctxgpu = device ? canvas.getContext("webgpu") : null;
  const format = device ? navigator.gpu.getPreferredCanvasFormat() : null;
  let configured = false;
  let trusted = false;
  let readback = null;
  let ring = null;                                                 // [RING] output copies
  const drawers = new Map();
  const counts = { filtered: 0, plain: 0, crc_mismatch: 0, unknown_version: 0, late: 0 };
  // decode, check and filter one frame; returns { row, draw, done }
  const process = async (frame) => {
    const n = byTs.get(frame.timestamp);
    byTs.delete(frame.timestamp);
    const k = n % units.length;
    const W = frame.displayWidth, H = frame.displayHeight;
    if (!configured) {
      canvas.width = W; canvas.height = H;
      if (device) ctxgpu.configure({ device, format, alphaMode: "opaque" });
      configured = true;
    }
    const { own, tracked } = info[k];
    const { buf, planes } = await readFrame(frame);
    const layout = frameLayout(frame, planes, buf.byteLength);
    if (k === 0) trusted = false;                                  // a loop restarts the stream
    let crcOk = null;
    if (own) {
      crcOk = frameCrc(buf, layout, W, H) === own.crc;
      if (!crcOk) counts.crc_mismatch++;
      const known = models && models.has(own.version);
      if (!known) counts.unknown_version++;
      trusted = crcOk && known;
    }
    const filterOn = !!(device && trusted && tracked && tracked.level !== OFF);
    const row = { i: n, pts: ptsOf(n), version: tracked ? tracked.version : null, level: tracked ? tracked.level : null,
                  message: !!own, crc_ok: crcOk, shown: filterOn ? "filter" : "plain" };
    counts[filterOn ? "filtered" : "plain"]++;
    if (!device) {                                                 // no WebGPU: the plain picture
      const copy = mode === "play" ? frame.clone() : null;
      frame.close();
      return { row, draw: () => { if (copy) { ctx2d.drawImage(copy, 0, 0); copy.close(); } }, done: Promise.resolve() };
    }
    frame.close();
    const f = filterOn ? await models.get(tracked.version) : await models.any();
    f.setFrame(W, H, layout);
    if (filterOn) f.setLevel(tracked.level);
    device.queue.writeBuffer(f.pix, 0, buf);
    const enc = device.createCommandEncoder();
    f.encode(enc, { off: !filterOn });
    let draw = null;
    if (mode === "play") {
      if (!ring || ring[0].size !== f.outBytes) {
        ring = Array.from({ length: RING }, () => device.createBuffer({ size: f.outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
        drawers.clear();
      }
      const j = n % RING;
      enc.copyBufferToBuffer(f.out, 0, ring[j], 0, f.outBytes);
      const key = `${f.meta.sha256}:${j}`;
      if (!drawers.has(key)) drawers.set(key, f.drawer(ctxgpu, format, ring[j]));
      draw = () => { const e = device.createCommandEncoder(); drawers.get(key)(e); device.queue.submit([e.finish()]); };
    } else {
      if (!readback || readback.size !== f.outBytes) {
        readback = device.createBuffer({ size: f.outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      enc.copyBufferToBuffer(f.out, 0, readback, 0, f.outBytes);
    }
    device.queue.submit([enc.finish()]);
    if (mode === "verify") {
      await readback.mapAsync(GPUMapMode.READ);
      const out = new Uint8Array(readback.getMappedRange().slice(0));
      readback.unmap();
      row.in = await sha(tightI420(buf, layout, W, H));
      row.out = await sha(out);
    }
    return { row, draw, done: device.queue.onSubmittedWorkDone() };
  };
  status(`${mode}: ${src.container}, ${units.length} access units, ${results.messages} side messages, ` +
         `${src.audio.length} audio frames, ${gpu ? gpu.vendor + " " + gpu.architecture : "no WebGPU"}`);
  if (mode === "verify") {
    for (let i = 0; i < total; i++) {
      const { row, done } = await process(await waitFrame());
      await done;
      results.frames.push(row);
    }
  } else {
    const delayMs = Number(q.get("delay") || 3) * tick / 90;
    results.delay_ms = delayMs;
    // warm-up (as the H3 bench): load the stream's models, run 10 frames untimed
    if (models) {
      for (const v of new Set(info.filter((x) => x.own && models.has(x.own.version)).map((x) => x.own.version))) await models.get(v);
    }
    const warm = Math.min(10, total);
    for (let i = 0; i < warm; i++) { const p = await process(await waitFrame()); await p.done; if (p.draw) p.draw(); }
    results.warmup_frames = warm;
    // audio on the audio clock, at the same instants as the frames (PTS slot + delay)
    let actx = null;
    const useAudio = q.get("audio") !== "0" && src.audio.length && src.audioConfig && "AudioDecoder" in window;
    let audioBufs = [];
    if (useAudio) {
      actx = await startAudio(src.audioConfig.sampleRate);
      audioBufs = await decodeAudio(actx, src.audio, src.audioConfig);
      results.audio = { sample_rate: actx.sampleRate, base_latency_s: actx.baseLatency,
                        output_latency_s: actx.outputLatency, decoded: audioBufs.length };
    }
    results.visible_at_start = document.visibilityState === "visible";
    results.hidden_during_run = false;
    document.addEventListener("visibilitychange", () => { if (document.visibilityState !== "visible") results.hidden_during_run = true; });
    const ptsStart = ptsOf(warm);
    const ptsEnd = ptsOf(total - 1) + tick;
    const t0 = performance.now() + 200;                             // the first slot, 200 ms ahead
    const present = (pts) => t0 + (pts - ptsStart) / 90 + delayMs;  // performance time to show and hear
    // audio for the whole run, in presentation order; scheduled a little at a time, about 1 s
    // ahead of the clock (scheduling it all at once blocked the page for ~300 ms at the start)
    const audioQueue = [];
    let topUp = () => {};
    if (actx) {
      for (let pass = 0; pass * span <= ptsEnd + span; pass++) {
        for (const a of audioBufs) {
          const pts = a.pts - pts0 + pass * span;
          if (pts >= ptsStart && pts < ptsEnd) audioQueue.push({ pts, buffer: a.buffer });
        }
      }
      audioQueue.sort((x, y) => x.pts - y.pts);
      // the audio clock's output timestamp maps context time to the time a sample is heard
      const ots = actx.getOutputTimestamp();
      const toCtx = (T) => ots.contextTime + (T - ots.performanceTime) / 1000;
      Object.assign(results.audio, { scheduled: 0, late: 0, clock: { contextTime: ots.contextTime, performanceTime: ots.performanceTime } });
      let qi = 0;
      topUp = () => {
        const horizon = performance.now() + 1000;
        while (qi < audioQueue.length && present(audioQueue[qi].pts) < horizon) {
          const a = audioQueue[qi++];
          const when = toCtx(present(a.pts));
          if (when < actx.currentTime) { results.audio.late++; continue; }
          const s = actx.createBufferSource();
          s.buffer = a.buffer;
          s.connect(actx.destination);
          s.start(when);
          results.audio.scheduled++;
        }
      };
      topUp();
    }
    // frames arrive at their PTS slots, are filtered, and drawn at slot + delay (when the audio
    // for the same PTS is heard)
    const offsets = [];
    const inflight = [];
    for (let i = warm; i < total; i++) {
      const T = present(ptsOf(i));
      topUp();
      const wait = T - delayMs - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      const p = await process(await waitFrame());
      const shown = p.done.then(() => new Promise((resolve) => {
        const lateBy = performance.now() - T;
        if (lateBy > 0) counts.late++;
        setTimeout(() => { p.draw(); offsets.push(performance.now() - T); resolve(); }, Math.max(0, -lateBy));
      }));
      inflight.push(shown);
      if (results.frames.length < 2000) results.frames.push(p.row);
      while (inflight.length >= RING - 1) await inflight.shift();
    }
    await Promise.all(inflight);
    topUp();
    results.elapsed_s = (performance.now() - t0) / 1000;
    // a frame drawn at tv while its audio is heard at T: tv - T (positive: the picture after the
    // sound). The canvas-to-screen step (the next display refresh) is not visible to the page.
    const signed = offsets.slice().sort((a, b) => a - b);
    const abs = offsets.map(Math.abs).sort((a, b) => a - b);
    results.draw_minus_audio_ms = { median: signed[Math.floor(signed.length / 2)], min: signed[0],
                                    max: signed[signed.length - 1], p95_abs: abs[Math.floor(abs.length * 0.95)] };
    results.fps = 90000 / tick;
    if (actx) await actx.close();
  }
  decoder.close();
  results.counts = counts;
  log(JSON.stringify({ ...results, frames: results.frames.length }, null, 1));
  await post(name, results);
  status(`done: ${counts.filtered} filtered, ${counts.plain} plain, ${counts.crc_mismatch} CRC mismatches, ${counts.late} late`);
}

main().catch((e) => { status(`failed: ${e.message}`); log(e.stack); post(q.get("name") || "player_error", { error: String(e), stack: e.stack }); });
