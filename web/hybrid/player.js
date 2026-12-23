// The web player (docs/PLAN_hybrid.md, "What gets built: Receiver"; R12, R18, R19, R20, R22).
//
//   player.html?stream=/scratch/x.ts|x.264[&models=models.json][&fps=30][&delay=3][&decoder=probe]
//              [&seconds=60][&mode=play|verify][&audio=0][&name=N]
//   player.html?live=/live/<name>.ts[&buffer=300][&decoder=software|hardware][&seconds=0][&audio=0]
//              [&beeps=1][&wait=120][&clock=1][&name=N]
//   both: [&fail=...] causes a failure on purpose (web/hybrid/plain.js), [&check=1] compares what the
//   plain canvas shows with the decoded frame once a second
//
// live: the stream is read as it arrives (MPEG-TS over HTTP from the relay in web/hybrid/serve.py,
// which starts a viewer at the last keyframe) and played on a clock: a frame with timestamp PTS is
// shown at (arrival of the first frame) + (PTS - first PTS) + `buffer` ms, which covers network
// jitter and the filter's time. Each frame's arrival, ready, due and drawn wall-clock times are
// recorded, to join with the sender's capture times (scripts/hybrid_live_check.py). The decoder
// probe is not used live (it would hold 30 frames before starting). Sound (AAC) is decoded as it
// arrives and heard when the picture with the same timestamp is shown (web/hybrid/livesound.js);
// the picture never waits for it: where the browser wants a click before it plays sound, the
// picture runs and the sound joins after the click. `beeps=1` (test sound) also records where each
// beep starts in the decoded sound. For a viewer on another machine: `wait` waits this many
// seconds for the stream to start, and `clock=1` compares this machine's clock with the server's
// before and after the run, to join the two machines' times.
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
//   - otherwise (no message yet, level 15 "off", CRC mismatch, unknown version): the decoded frame
//     itself.
// Where the filter cannot run at all (no WebGPU, no graphics chip, a GPU error, the device lost in
// the middle, frames the page may not read), the decoded frame is drawn on a plain 2D canvas at the
// same moment, with its sound, and the page says why (web/hybrid/plain.js). A frame whose
// filter is not done when it is due is drawn unfiltered too, so a slow filter never delays the video.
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
import { demuxTS, isTS, TSDemuxer } from "./ts.js";
import { LiveSound, BeepFinder } from "./livesound.js";
import { Gpu, PlainScreen, pictureError } from "./plain.js";

const q = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const log = (s) => { $("log").textContent += s + "\n"; };
const status = (s) => { $("status").textContent = s; };
const RING = 4;

// Run f at page time T. A timer set 32 ms or more ahead runs on Windows' coarse clock and fires up
// to 16 ms late; a short one is within 2 ms (measured 2026-12-23). So: a long wait to 20 ms before,
// then a short one.
function at(T, f) {
  const early = T - performance.now() - 20;
  if (early > 0) setTimeout(() => setTimeout(f, Math.max(0, T - performance.now())), early);
  else setTimeout(f, Math.max(0, T - performance.now()));
}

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

// One decoded frame, copied out of the decoder: its bytes and their layout or, where the page may
// not read them, a picture only the browser can draw (`bitmap`)
async function takeFrame(frame, fail) {
  const W = frame.displayWidth, H = frame.displayHeight;
  let buf = null, layout = null, bitmap = null;
  try {
    const r = await readFrame(frame);
    layout = frameLayout(frame, r.planes, r.buf.byteLength);
    buf = r.buf;
  } catch (e) { layout = null; }
  const original = { buf, layout };                               // for check=1
  if (fail === "frames") buf = null;
  if (!buf) bitmap = await createImageBitmap(frame);
  frame.close();
  return { W, H, buf, layout, bitmap, original };
}

// Draw a taken frame on the plain canvas. For every 30th one with check=1 it returns the comparison
// with what was decoded, to be run once the drawing time is noted (it takes 20-30 ms).
function drawPlain(screen, x, row) {
  screen.draw(x);
  row.screen = "plain";
  if (q.get("check") !== "1" || row.n % 30 !== 0 || !x.original.buf) return null;
  return () => {
    row.picture_error = pictureError(screen.ctx.getImageData(0, 0, x.W, x.H).data, x.original.buf, x.original.layout, x.W, x.H);
  };
}

// a frame meant for the filter is shown without it: the GPU stopped, or it was not done in time (busy)
function unfiltered(row, counts, G) {
  if (row.shown !== "filter") return;
  row.shown = "plain"; counts.filtered--; counts.plain++;
  if (G.ok) counts.busy++;
}

const UNREADABLE = "the page cannot read this device's decoded frames";
const noFilter = (why) => `normal video, without the filter: ${why}`;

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

const knows = (table, version) => String(version) in table;

// The models the player keeps (R22): version -> IntFilter, created when first needed
class Models {
  constructor(device, table) { this.device = device; this.table = table; this.cache = new Map(); }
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

// AAC frames ({ pts, data }) in, AudioBuffers out: onBuffer(pts, buffer) (WebCodecs AudioDecoder)
function makeAudioDecoder(ctx, config, onBuffer) {
  const decoder = new AudioDecoder({
    output: (data) => {
      const buf = ctx.createBuffer(data.numberOfChannels, data.numberOfFrames, data.sampleRate);
      for (let c = 0; c < data.numberOfChannels; c++) {
        const plane = new Float32Array(data.numberOfFrames);
        data.copyTo(plane, { planeIndex: c, format: "f32-planar" });
        buf.copyToChannel(plane, c);
      }
      const pts = Math.round(data.timestamp * 90000 / 1e6);
      data.close();
      onBuffer(pts, buf);
    },
    error: (e) => log(`audio decode error: ${e.message}`) });
  decoder.configure({ codec: "mp4a.40.2", sampleRate: config.sampleRate, numberOfChannels: config.channels,
                      description: config.description });
  return decoder;
}

const audioChunk = (a) => new EncodedAudioChunk({ type: "key", timestamp: Math.round(a.pts * 1e6 / 90000), data: a.data });

// decode a whole audio track to AudioBuffers [{ pts, buffer }]
async function decodeAudio(ctx, audio, config) {
  const out = [];
  const decoder = makeAudioDecoder(ctx, config, (pts, buffer) => out.push({ pts, buffer }));
  for (const a of audio) decoder.decode(audioChunk(a));
  await decoder.flush();
  decoder.close();
  return out;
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
  const fail = q.get("fail") || "";
  const G = await Gpu.open({ power: q.get("power") || undefined, fail });
  const device = G.device, gpu = G.info;
  const models = device ? new Models(device, table) : null;
  // the stream's models, loaded and compiled before anything is timed
  await G.tryStart(async () => {
    for (const v of new Set(info.filter((x) => x.own && knows(table, x.own.version)).map((x) => x.own.version))) await models.get(v);
    await models.any();
  });
  results.gpu = gpu;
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
  const screen = new PlainScreen(canvas);
  const ctxgpu = G.ok ? canvas.getContext("webgpu") : null;
  const format = G.ok ? navigator.gpu.getPreferredCanvasFormat() : null;
  let configured = false;
  let trusted = false;
  let readback = null;
  let ring = null;                                                 // [RING] output copies
  const drawers = new Map();
  const counts = { filtered: 0, plain: 0, crc_mismatch: 0, unknown_version: 0, late: 0, busy: 0 };
  // decode, check and filter one frame; returns { row, draw, done }
  let last = null;                                                 // the frame taken last
  const process = async (frame) => {
    const n = byTs.get(frame.timestamp);
    byTs.delete(frame.timestamp);
    const k = n % units.length;
    const x = await takeFrame(frame, fail);
    const { W, H, buf, layout } = x;
    if (!buf) G.stop(UNREADABLE);
    if (!configured && G.ok) {
      canvas.width = W; canvas.height = H;
      ctxgpu.configure({ device, format, alphaMode: "opaque" });
      configured = true;
    }
    const { own, tracked } = info[k];
    if (k === 0) trusted = false;                                  // a loop restarts the stream
    let crcOk = null;
    if (own && buf) {
      crcOk = frameCrc(buf, layout, W, H) === own.crc;
      if (!crcOk) counts.crc_mismatch++;
      const known = knows(table, own.version);
      if (!known) counts.unknown_version++;
      trusted = crcOk && known;
    }
    last = x;
    const filterOn = !!(G.ok && trusted && tracked && tracked.level !== OFF);
    const row = { i: n, n, pts: ptsOf(n), version: tracked ? tracked.version : null, level: tracked ? tracked.level : null,
                  message: !!own, crc_ok: crcOk, shown: filterOn ? "filter" : "plain" };
    const plainly = () => { unfiltered(row, counts, G); return drawPlain(screen, x, row); };
    counts[filterOn ? "filtered" : "plain"]++;
    if (!G.ok || (mode === "play" && G.behind())) return { row, draw: mode === "play" ? plainly : null, plainly, done: Promise.resolve() };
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
      const drawer = drawers.get(key);
      draw = () => {
        if (!G.ok) return plainly();                               // lost while this frame waited
        const e = device.createCommandEncoder(); drawer(e); device.queue.submit([e.finish()]);
        screen.hide();
        row.screen = "gpu";
        return null;
      };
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
    return { row, draw, plainly, done: G.finished() };
  };
  const tell = () => status(`${mode}: ${src.container}, ${units.length} access units, ${results.messages} side messages, ` +
    `${src.audio.length} audio frames, ${G.ok ? gpu.vendor + " " + gpu.architecture : noFilter(G.why)}`);
  G.onStop = tell;
  tell();
  if (mode === "verify") {
    for (let i = 0; i < total; i++) {
      const { row, done } = await process(await waitFrame());
      await done;
      results.frames.push(row);
    }
  } else {
    const delayMs = Number(q.get("delay") || 3) * tick / 90;
    results.delay_ms = delayMs;
    // warm-up (as the H3 bench): run 10 frames untimed
    const warm = Math.min(10, total);
    for (let i = 0; i < warm; i++) { const p = await process(await waitFrame()); await p.done; if (p.draw) p.draw(); }
    results.warmup_frames = warm;
    // a file can wait: play once every filter of the stream keeps up five times in a row (5 s at most)
    const tw = performance.now();
    for (const v of G.ok ? new Set(info.filter((x) => x.own && knows(table, x.own.version)).map((x) => x.own.version)) : []) {
      const f = await models.get(v);
      f.setFrame(last.W, last.H, last.layout);
      f.setLevel(7);
      for (let good = 0; G.ok && good < 5 && performance.now() - tw < 5000;) {
        const t = performance.now(), e = device.createCommandEncoder();
        device.queue.writeBuffer(f.pix, 0, last.buf);
        f.encode(e, { off: false });
        device.queue.submit([e.finish()]);
        await G.finished();
        good = performance.now() - t < 0.7 * tick / 90 ? good + 1 : 0;
      }
    }
    results.settle_ms = performance.now() - tw;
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
    G.startTest();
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
      let ready = false;
      p.done.then(() => { ready = true; });
      const shown = new Promise((resolve) => {
        if (performance.now() > T) counts.late++;
        at(T, () => {
          const check = ready ? p.draw() : p.plainly(), now = performance.now();
          offsets.push(now - T);
          p.row.due = performance.timeOrigin + T; p.row.drawn = performance.timeOrigin + now;
          if (check) check();
          resolve();
        });
      });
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
  results.no_filter = G.why;
  results.plain_colours = screen.used ? (screen.own ? "own" : "browser") : null;
  results.test_lost_at = G.lostAt || null;
  log(JSON.stringify({ ...results, frames: results.frames.length }, null, 1));
  await post(name, results);
  status(`done: ${counts.filtered} filtered, ${counts.plain} plain, ${counts.crc_mismatch} CRC mismatches, ${counts.late} late` +
         (G.why ? `; ${noFilter(G.why)}` : ""));
}

// This machine's clock against the server's: 15 questions, the answer with the shortest round trip.
// server time = wall + offset_ms, wrong by at most half the round trip
async function compareClocks(wall) {
  let best = null;
  for (let i = 0; i < 15; i++) {
    const a = wall(performance.now());
    const { ms } = await (await fetch("/clock")).json();
    const b = wall(performance.now());
    if (!best || b - a < best.rtt_ms) best = { offset_ms: ms - (a + b) / 2, rtt_ms: b - a, at: (a + b) / 2 };
  }
  return best;
}

async function liveMain() {
  if (!("VideoDecoder" in window)) {
    throw new Error(window.isSecureContext ? "this browser has no video decoder for pages (WebCodecs)"
      : "the browser gives its video decoder and graphics only to https pages");
  }
  const name = q.get("name") || "live";
  const bufferMs = Number(q.get("buffer") || 300);
  const seconds = Number(q.get("seconds") || 0);
  const wall = (t) => performance.timeOrigin + t;                 // ms since the epoch
  const table = (await (await fetch(q.get("models") || "models.json")).json()).versions;
  const fail = q.get("fail") || "";
  const G = await Gpu.open({ power: q.get("power") || undefined, fail });
  const device = G.device, gpu = G.info;
  const models = device ? new Models(device, table) : null;
  const canvas = $("view");
  const screen = new PlainScreen(canvas);
  const ctxgpu = G.ok ? canvas.getContext("webgpu") : null;
  const format = G.ok ? navigator.gpu.getPreferredCanvasFormat() : null;
  // Warm-up before connecting: every model runs once (filter, "off" and draw) on a tiny frame.
  // The browser compiles a pipeline on its first use, which took the first live frame 6.4 s on
  // the Intel GPU (2026-12-18); shaders do not depend on the frame size.
  let warmMs = 0;
  await G.tryStart(async () => {
    const t = performance.now();
    const W = 64, H = 64, tiny = new Uint8Array(W * H * 3 / 2).fill(128);
    const layout = { nv12: false, ystride: W, cstride: W / 2, coff: W * H, voff: W * H * 5 / 4, bytes: tiny.length };
    canvas.width = W; canvas.height = H;
    ctxgpu.configure({ device, format, alphaMode: "opaque" });
    for (const v of Object.keys(table)) {
      const f = await models.get(Number(v));
      f.setFrame(W, H, layout);
      f.setLevel(7);
      for (const off of [false, true]) {
        device.queue.writeBuffer(f.pix, 0, tiny);
        const e = device.createCommandEncoder();
        f.encode(e, { off });
        f.drawer(ctxgpu, format)(e);
        device.queue.submit([e.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
    }
    warmMs = performance.now() - t;
  });
  const clock = q.get("clock") === "1" ? { before: await compareClocks(wall) } : null;
  const results = { mode: "live", clock, url: q.get("live"), buffer_ms: bufferMs, warmup_ms: warmMs, gpu, user_agent: navigator.userAgent, frames: [] };
  // The sound's own output, opened before connecting so that its clock already runs when the first
  // sound comes. A browser that wants a click first leaves it suspended: the click starts it.
  const sctx = q.get("audio") !== "0" && "AudioDecoder" in window
    ? new AudioContext({ sampleRate: 48000, latencyHint: "interactive" }) : null;
  const sound = sctx ? new LiveSound(sctx) : null;
  if (sctx && sctx.state !== "running") {                         // a click counts before the stream, too
    document.addEventListener("click", () => sctx.resume(), { once: true });
    sctx.addEventListener("statechange", () => { if (sctx.state === "running") $("sound").textContent = ""; });
  }
  const beeps = q.get("beeps") === "1" ? new BeepFinder() : null;
  let soundDecoder = null, soundFrames = 0;
  const hear = (a, config) => {                                   // one AAC frame, as it arrives
    if (!sound || a.pts === null || (soundDecoder && soundDecoder.state !== "configured")) return;
    if (!soundDecoder) {
      soundDecoder = makeAudioDecoder(sctx, config, (pts, buffer) => {
        if (beeps) beeps.push(pts, buffer.getChannelData(0), buffer.sampleRate);
        sound.push(pts, buffer);
      });
      if (sctx.state !== "running") $("sound").textContent = "click the page for sound";
    }
    soundFrames++;
    soundDecoder.decode(audioChunk(a));
  };
  for (let i = 0; sound && i < 100 && sound.readings.length < 20; i++) {   // 0.2 s; at most 1 s
    if (i >= 30 && sctx.state !== "running") break;                         // it wants a click
    sound.sample();
    await new Promise((r) => setTimeout(r, 10));
  }
  // read the stream as it arrives
  const giveUp = performance.now() + 1000 * Number(q.get("wait") || 0);
  let res = await fetch(q.get("live"));
  while (res.status === 404 && performance.now() < giveUp) {
    status(`ready (${G.ok ? gpu.vendor + " " + gpu.architecture : noFilter(G.why)}): waiting for the stream` +
           (sctx && sctx.state !== "running" ? "; click the page now to allow sound" : ""));
    await new Promise((r) => setTimeout(r, 500));
    res = await fetch(q.get("live"));
  }
  if (!res.ok) throw new Error(`live stream: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const demux = new TSDemuxer();
  const arrived = [];
  let ended = false, wake = null;
  const notify = () => { if (wake) { const w = wake; wake = null; w(); } };
  (async () => {
    for (;;) {
      const { value, done } = await reader.read();
      const r = done ? demux.flush() : demux.push(value);
      const now = performance.now();
      for (const v of r.video) arrived.push({ ...v, arrival: now });
      for (const a of r.audio) hear(a, demux.audioConfig);
      if (done) { ended = true; notify(); return; }
      notify();
    }
  })().catch((e) => { log(`stream read: ${e.message}`); ended = true; notify(); });
  const nextUnit = async () => {
    for (;;) {
      if (arrived.length) return arrived.shift();
      if (ended) return null;
      await new Promise((r) => { wake = r; });
    }
  };
  const first = await nextUnit();
  if (!first) throw new Error("the live stream ended before its first frame");
  if (!first.key) throw new Error("the live stream did not start at a keyframe");
  const codec = codecString(first.data);
  const hw = q.get("decoder") === "hardware" ? "prefer-hardware" : "prefer-software";
  results.codec = codec; results.decoder = { rule: "fixed", hw };
  // The relay starts a viewer at the last keyframe, up to a GOP old, in one burst. The clock is
  // anchored to the newest frame of that burst (the live edge), not the keyframe: anchored to the
  // keyframe, playback stayed ~1 s behind live (2026-12-18). Frames older than the edge are still
  // decoded (later frames refer to them) and checked, but not shown.
  await new Promise((r) => setTimeout(r, 50));                    // let the burst be read
  const edge = arrived.length ? arrived[arrived.length - 1] : first;
  const P0 = edge.pts, A0 = edge.arrival;
  results.join = { keyframe_pts: first.pts, edge_pts: edge.pts, frames_before_edge: arrived.length };
  const due = (pts) => A0 + (pts - P0) / 90 + bufferMs;            // performance time to show
  if (sound) sound.start(due);
  const frames = [];
  const decoder = makeDecoder(codec, (f) => frames.push(f), hw);
  const byTs = new Map();
  const ringSize = Math.ceil(bufferMs / 33) + 4;
  let ring = null, configured = false, trusted = false;
  const drawers = new Map();
  const tracker = new LevelTracker();
  const counts = { filtered: 0, plain: 0, crc_mismatch: 0, unknown_version: 0, late: 0, busy: 0 };
  const inflight = [];
  let n = 0;
  results.hidden_during_run = document.visibilityState !== "visible";
  document.addEventListener("visibilitychange", () => { if (document.visibilityState !== "visible") results.hidden_during_run = true; });
  if (navigator.wakeLock) navigator.wakeLock.request("screen").catch(() => {});   // a phone stays on
  const tell = () => status(`live: ${results.url}, buffer ${bufferMs} ms, ` +
    (G.ok ? gpu.vendor + " " + gpu.architecture : noFilter(G.why)));
  G.onStop = () => { results.stopped_at_frame = n; tell(); };
  tell();
  G.startTest();
  const t0 = performance.now();
  for (let unit = first; unit; unit = await nextUnit()) {
    if (seconds && performance.now() - t0 > seconds * 1000) break;
    const own = readSide(unit.data);
    const tracked = tracker.next(own);
    const ts = Math.round((unit.pts - P0) * 1e6 / 90000);
    byTs.set(ts, { unit, own, tracked });
    decoder.decode(new EncodedVideoChunk({ type: unit.key ? "key" : "delta", timestamp: ts, data: unit.data }));
    while (!frames.length) await new Promise((r) => setTimeout(r, 1));
    const frame = frames.shift();
    const meta = byTs.get(frame.timestamp);
    byTs.delete(frame.timestamp);
    const x = await takeFrame(frame, fail);
    const { W, H, buf, layout } = x;
    if (!buf) G.stop(UNREADABLE);
    if (!configured && G.ok) { canvas.width = W; canvas.height = H; ctxgpu.configure({ device, format, alphaMode: "opaque" }); configured = true; }
    let crcOk = null;
    if (meta.own && buf) {
      crcOk = frameCrc(buf, layout, W, H) === meta.own.crc;
      if (!crcOk) counts.crc_mismatch++;
      const known = knows(table, meta.own.version);
      if (!known) counts.unknown_version++;
      trusted = crcOk && known;
    }
    const filterOn = !!(G.ok && trusted && meta.tracked && meta.tracked.level !== OFF);
    counts[filterOn ? "filtered" : "plain"]++;
    const T = due(meta.unit.pts);
    if (meta.unit.pts < P0) { if (x.bitmap) x.bitmap.close(); counts.skipped_at_join = (counts.skipped_at_join || 0) + 1; continue; }   // before the live edge
    const row = { n, pts: meta.unit.pts, arrival: wall(meta.unit.arrival), due: wall(T),
                  version: meta.tracked ? meta.tracked.version : null, level: meta.tracked ? meta.tracked.level : null,
                  message: !!meta.own, crc_ok: crcOk, shown: filterOn ? "filter" : "plain" };
    // on the GPU: the picture into a buffer of the ring, to be drawn when it is due
    let drawer = null, ready = false;
    if (G.ok && !G.behind()) {
      try {
        const f = filterOn ? await models.get(meta.tracked.version) : await models.any();
        f.setFrame(W, H, layout);
        if (filterOn) f.setLevel(meta.tracked.level);
        device.queue.writeBuffer(f.pix, 0, buf);
        if (!ring || ring[0].size !== f.outBytes) {
          ring = Array.from({ length: ringSize }, () => device.createBuffer({ size: f.outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          drawers.clear();
        }
        const j = n % ringSize;
        const enc = device.createCommandEncoder();
        f.encode(enc, { off: !filterOn });
        enc.copyBufferToBuffer(f.out, 0, ring[j], 0, f.outBytes);
        device.queue.submit([enc.finish()]);
        const key = `${f.meta.sha256}:${j}`;
        if (!drawers.has(key)) drawers.set(key, f.drawer(ctxgpu, format, ring[j]));
        drawer = drawers.get(key);
        G.finished().then(() => { ready = true; row.ready = wall(performance.now()); });
      } catch (e) { G.stop(`a graphics error: ${e.message}`); }
    }
    const shown = new Promise((resolve) => {
      if (performance.now() > T) { counts.late++; row.late = true; }
      at(T, () => {
        let check = null;
        if (G.ok && ready) {
          const e = device.createCommandEncoder(); drawer(e); device.queue.submit([e.finish()]);
          screen.hide();
          row.screen = "gpu";
        } else {                                                   // no filter, or not done in time
          unfiltered(row, counts, G);
          check = drawPlain(screen, x, row);
        }
        row.drawn = wall(performance.now());
        if (sound) row.after_sound_ms = sound.heardAgo(row.pts);   // positive: the sound came first
        if (check) check();
        resolve();
      });
    });
    inflight.push(shown);
    results.frames.push(row);
    n++;
    while (inflight.length >= ringSize - 1) await inflight.shift();
  }
  await Promise.all(inflight);
  try { await reader.cancel(); } catch (e) { /* ended */ }
  if (clock) clock.after = await compareClocks(wall);
  decoder.close();
  if (sound && soundFrames) {
    results.sound = { config: { ...demux.audioConfig, description: undefined }, received: soundFrames, state: sctx.state,
                      sample_rate: sctx.sampleRate, base_latency_s: sctx.baseLatency,
                      output_latency_s: sctx.outputLatency, counts: sound.counts,
                      first_pts: sound.first, last_pts: sound.last, anchors: sound.anchors,
                      beeps: beeps ? beeps.starts : null };
  }
  if (sctx) await sctx.close();
  results.counts = counts;
  results.no_filter = G.why;
  results.plain_colours = screen.used ? (screen.own ? "own" : "browser") : null;
  results.test_lost_at = G.lostAt || null;
  results.elapsed_s = (performance.now() - t0) / 1000;
  log(JSON.stringify({ ...results, frames: results.frames.length, sound: results.sound && { ...results.sound, beeps: undefined } }, null, 1));
  await post(name, results);
  status(`live done: ${n} frames, ${counts.filtered} filtered, ${counts.late} late, ${counts.crc_mismatch} CRC mismatches` +
         (G.why ? `; ${noFilter(G.why)}` : ""));
}

(q.get("live") ? liveMain() : main()).catch((e) => { status(`failed: ${e.message}`); log(e.stack); post(q.get("name") || "player_error", { error: String(e), stack: e.stack }); });
