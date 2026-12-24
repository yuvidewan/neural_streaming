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
// Frames are matched to their access units, so decode and display order may differ. A damaged stream never
// ends the playback (web/hybrid/intake.js, R20): what cannot be decoded is left out, the last picture
// stays, and after damage that was noticed the filter waits for a keyframe whose CRC is right.
// play: a frame "arrives" at its PTS slot and is shown `delay` frame times later (100 ms at
// 30 frames/s, the H3 protocol): filtered frames wait in a ring of GPU buffers until then; a frame
// not ready by then is shown when ready and counted late. Audio (AAC) is decoded and scheduled on
// the audio clock for the same instants (PTS slot + delay), using the audio clock's output
// timestamps, so the delay the filter needs moves sound and picture together; the page measures
// how far each frame's draw is from its audio. verify: every frame is filtered, read back and
// hashed for scripts/hybrid_player_check.py. Results are POSTed to /result?name=N.

import { IntFilter, accessUnits, codecString } from "./filter.js";
import { readSide, LevelTracker, frameCrc, OFF } from "./sei.js";
import { isTS } from "./ts.js";
import { Reader, Intake, Trust, SoundIntake } from "./intake.js";
import { LiveSound, BeepFinder } from "./livesound.js";
import { Gpu, PlainScreen, pictureError } from "./plain.js";

const q = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const log = (s) => { $("log").textContent += s + "\n"; };
const status = (s) => { $("status").textContent = s; };
const RING = 4;
const errors = [];                                                // of the page itself; there should be none
addEventListener("error", (e) => errors.push(e.message));
addEventListener("unhandledrejection", (e) => errors.push(String(e.reason && e.reason.stack || e.reason)));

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
  const { width: W, height: H } = frame.visibleRect;
  const never = frame.format === null || fail === "frames";       // the page may not read this device's frames
  let buf = null, layout = null, bitmap = null;
  try {
    const r = await readFrame(frame);
    layout = frameLayout(frame, r.planes, r.buf.byteLength);
    buf = r.buf;
  } catch (e) { layout = null; }
  const original = { buf, layout };                               // for check=1
  if (fail === "frames") buf = null;
  if (!buf) { try { bitmap = await createImageBitmap(frame); } catch (e) { /* nothing to draw */ } }
  frame.close();
  return { W, H, buf, layout, bitmap, original, never };
}

// a size the filter's buffers are made for (a damaged or false header can announce anything)
const fits = (W, H) => W % 2 === 0 && H % 2 === 0 && W * H * 3 / 2 % 4 === 0 && W * H <= 4096 * 2304;
const resize = (canvas, W, H) => { if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; } };

// Draw a taken frame on the plain canvas. For every 30th one with check=1 it returns the comparison
// with what was decoded, to be run once the drawing time is noted (it takes 20-30 ms).
function drawPlain(screen, x, row) {
  if (!x.buf && !x.bitmap) return null;                           // the last picture stays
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

const newDecoder = (output, error) => new VideoDecoder({ output, error });
const decoderConfig = (hw) => ({ hardwareAcceleration: hw, optimizeForLatency: true });

async function probeDecoder(units) {
  const times = {};
  const n = Math.min(30, units.length);
  for (const hw of ["prefer-hardware", "prefer-software"]) {
    const intake = new Intake(newDecoder, decoderConfig(hw));
    let i = 0, done = 0, ended = false;
    const t0 = performance.now();
    for (;;) {
      while (i < n && intake.room(2, 2)) intake.feed({ ...units[i++] });
      const p = intake.next();
      if (p) {
        try { await readFrame(p.frame); done++; } catch (e) { /* not a frame the page can use */ }
        p.frame.close();
      } else if (i < n) { intake.check(); await new Promise((r) => setTimeout(r, 1)); } else if (ended) break;
      else { ended = true; await intake.finish(); }
    }
    times[hw] = done ? (performance.now() - t0) / done : Infinity;
    intake.close();
  }
  return { pick: times["prefer-hardware"] < times["prefer-software"] ? "prefer-hardware" : "prefer-software", times };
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

const playable = (u) => { if (!u.key) return false; try { return !!codecString(u.data); } catch (e) { return false; } };

// the stream: access units with their places on a 90 kHz clock, and the audio if any
function loadStream(bytes, fps) {
  if (!bytes.length) throw new Error("this file is empty");
  const ts = isTS(bytes);
  let units = [], audio = [], damage = null;
  if (ts) {
    const reader = new Reader();
    const all = reader.push(bytes).concat(reader.flush());
    units = all.filter((x) => x.video);
    audio = all.filter((x) => !x.video && x.pts !== null);
    const reorders = reader.timeline.reorders;
    // a picture placed behind later ones was put there by a damaged timestamp
    let least = Infinity;
    for (let i = units.length - 1; i >= 0; i--) {
      const u = units[i];
      if (!reorders && u.hole) u.damaged = true;
      if (u.pts > least + (reorders ? 45000 : 0)) u.pts = least;
      least = Math.min(least, u.pts);
    }
    damage = { lost_packets: reader.demux.lost, ...reader.timeline.counts };
  } else {
    const tracker = new LevelTracker();
    units = accessUnits(bytes).map((u, i) => {
      const own = readSide(u.data);
      return { ...u, pts: Math.round(i * 90000 / fps), own, tracked: tracker.next(own) };
    });
  }
  const first = units.findIndex(playable);
  if (first < 0) throw new Error("there is no playable H.264 video in this file");
  units = units.slice(first);
  // the time from one frame to the next: the mean, or the usual step where frames are missing
  const places = units.map((u) => u.pts).sort((a, b) => a - b);
  const mean = (places[places.length - 1] - places[0]) / (places.length - 1);
  const usual = places.slice(1).map((p, i) => p - places[i]).filter((d) => d > 0).sort((a, b) => a - b);
  const step = usual.length ? usual[(usual.length - 1) >> 1] : 90000 / fps;
  const tick = Math.abs(mean - step) <= 0.02 * step ? mean : step;
  return { container: ts ? "mpegts" : "annexb", units, audio, audioConfig: audio.length ? audio[0].config : null,
           codec: codecString(units[0].data), tick, end: places[places.length - 1] + tick, damage };
}

// AAC frames ({ pts, data }) in, AudioBuffers out: onBuffer(pts, buffer) (WebCodecs AudioDecoder)
function makeAudioDecoder(ctx, config, onBuffer, onError) {
  const decoder = new AudioDecoder({
    output: (data) => {
      try {
        const buf = ctx.createBuffer(data.numberOfChannels, data.numberOfFrames, data.sampleRate);
        for (let c = 0; c < data.numberOfChannels; c++) {
          const plane = new Float32Array(data.numberOfFrames);
          data.copyTo(plane, { planeIndex: c, format: "f32-planar" });
          buf.copyToChannel(plane, c);
        }
        onBuffer(Math.round(data.timestamp * 90000 / 1e6), buf);
      } catch (e) { log(`sound: ${e.message}`); }                  // a kind of sound the page cannot play
      data.close();
    },
    error: onError });
  decoder.configure({ codec: "mp4a.40.2", sampleRate: config.sampleRate, numberOfChannels: config.channels,
                      description: config.description });
  return decoder;
}

const audioChunk = (a) => new EncodedAudioChunk({ type: "key", timestamp: Math.round(a.pts * 1e6 / 90000), data: a.data });

// decode a whole audio track to AudioBuffers [{ pts, buffer }]
async function decodeAudio(ctx, audio) {
  const out = [];
  const intake = new SoundIntake((config, onError) => makeAudioDecoder(ctx, config, (pts, buffer) => out.push({ pts, buffer }), onError), log);
  for (const a of audio) intake.feed(() => audioChunk(a), a.config, a.pts);
  await intake.finish();
  intake.close();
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
  const res = await fetch(q.get("stream"));
  if (!res.ok) throw new Error(`the video could not be loaded (HTTP ${res.status})`);
  const src = loadStream(new Uint8Array(await res.arrayBuffer()), fps);
  const units = src.units;
  const table = (await (await fetch(q.get("models") || "models.json")).json()).versions;
  const pts0 = units[0].pts;
  const tick = src.tick, span = src.end - pts0;                    // one pass of the stream (90 kHz)
  const results = { mode, container: src.container, codec: src.codec, units: units.length,
                    messages: units.filter((x) => x.own).length, audio_frames: src.audio.length,
                    frame_ticks: tick, damage: src.damage, user_agent: navigator.userAgent, frames: [] };
  const fail = q.get("fail") || "";
  const G = await Gpu.open({ power: q.get("power") || undefined, fail });
  const device = G.device, gpu = G.info;
  const models = device ? new Models(device, table) : null;
  const versions = new Set(units.filter((x) => x.own && knows(table, x.own.version)).map((x) => x.own.version));
  // the stream's models, loaded and compiled before anything is timed
  await G.tryStart(async () => {
    for (const v of versions) await models.get(v);
    await models.any();
  });
  results.gpu = gpu;
  const decoderRule = q.get("decoder") || "probe";
  const probe = decoderRule === "probe" ? await probeDecoder(units) : null;
  const hw = probe ? probe.pick : decoderRule === "software" ? "prefer-software" : "prefer-hardware";
  results.decoder = probe ? { rule: "probe", ...probe } : { rule: "fixed", hw };
  const intake = new Intake(newDecoder, decoderConfig(hw), { log });
  // presentation timestamp of the n-th frame sent (the stream loops in play mode)
  const ptsOf = (n) => units[n % units.length].pts - pts0 + Math.floor(n / units.length) * span;
  let total = units.length;
  if (mode !== "verify") {
    const ticks = Number(q.get("seconds") || 60) * 90000, passes = Math.floor(ticks / span);
    total = Math.max(1, passes * units.length + units.filter((u) => u.pts - pts0 < ticks - passes * span - tick / 2).length);
  }
  let next = 0, flushed = false;
  // the next decoded picture, or null at the end
  const nextPicture = async () => {
    for (;;) {
      if (next === units.length && !intake.counts.pictures) {
        await intake.finish();
        if (!intake.counts.pictures) throw new Error("none of the pictures in this file can be decoded");
      }
      while (intake.room() && next < total && !(next === units.length && !intake.counts.pictures)) {
        intake.feed({ ...units[next % units.length], n: next, pts: ptsOf(next) });
        next++;
      }
      const p = intake.next();
      if (p) return p;
      if (next < total) { intake.check(); await new Promise((r) => setTimeout(r, 1)); } else if (flushed) {
        if (!intake.counts.pictures) throw new Error("none of the pictures in this file can be decoded");
        return null;
      } else { flushed = true; await intake.finish(); }
    }
  };
  const canvas = $("view");
  const screen = new PlainScreen(canvas);
  const ctxgpu = G.ok ? canvas.getContext("webgpu") : null;
  const format = G.ok ? navigator.gpu.getPreferredCanvasFormat() : null;
  if (ctxgpu) ctxgpu.configure({ device, format, alphaMode: "opaque" });
  const trust = new Trust();
  let pass = 0, slot = 0, unreadable = 0;
  let readback = null;
  let ring = null, ringOf = null;                                  // [RING] output copies, and their picture size
  const drawers = new Map();
  const counts = { filtered: 0, plain: 0, crc_mismatch: 0, unknown_version: 0, late: 0, busy: 0 };
  // decode, check and filter one frame; returns { row, draw, done }
  let last = null;                                                 // the frame taken last
  const process = async ({ frame, unit, broken }) => {
    const { n, own, tracked } = unit;
    const x = await takeFrame(frame, fail);
    const { W, H, buf, layout } = x;
    unreadable = buf ? 0 : unreadable + 1;
    if (x.never || unreadable >= 5) G.stop(UNREADABLE);
    if (Math.floor(n / units.length) !== pass) { pass = Math.floor(n / units.length); trust.reset(); }   // the stream again
    let crcOk = null;
    if (own && buf) {
      crcOk = frameCrc(buf, layout, W, H) === own.crc;
      if (!crcOk) counts.crc_mismatch++;
      if (!knows(table, own.version)) counts.unknown_version++;
    }
    const trusted = trust.picture(unit.key, broken, crcOk, !!own && knows(table, own.version));
    const usable = !!buf && fits(W, H);
    if (usable) last = x;
    const filterOn = !!(G.ok && usable && trusted && tracked && tracked.level !== OFF);
    const row = { i: n, n, pts: unit.pts, broken: broken || undefined, version: tracked ? tracked.version : null, level: tracked ? tracked.level : null,
                  message: !!own, crc_ok: crcOk, shown: filterOn ? "filter" : "plain" };
    const plainly = () => { unfiltered(row, counts, G); return drawPlain(screen, x, row); };
    counts[filterOn ? "filtered" : "plain"]++;
    const plain = { row, draw: mode === "play" ? plainly : null, plainly, done: Promise.resolve() };
    if (!G.ok || !usable || (mode === "play" && G.behind())) return plain;
    try { return await onGpu(x, row, filterOn, plainly); } catch (e) { G.stop(`a graphics error: ${e.message}`); return plain; }
  };
  const onGpu = async ({ W, H, buf, layout }, row, filterOn, plainly) => {
    const f = filterOn ? await models.get(row.version) : await models.any();
    f.setFrame(W, H, layout);
    if (filterOn) f.setLevel(row.level);
    device.queue.writeBuffer(f.pix, 0, buf);
    const enc = device.createCommandEncoder();
    f.encode(enc, { off: !filterOn });
    let draw = null;
    if (mode === "play") {
      if (ringOf !== `${W}x${H}`) {
        ringOf = `${W}x${H}`;
        ring = Array.from({ length: RING }, () => device.createBuffer({ size: f.outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
        drawers.clear();
      }
      const j = slot++ % RING;
      enc.copyBufferToBuffer(f.out, 0, ring[j], 0, f.outBytes);
      const key = `${f.meta.sha256}:${j}`;
      if (!drawers.has(key)) drawers.set(key, f.drawer(ctxgpu, format, ring[j]));
      const drawer = drawers.get(key);
      draw = () => {
        if (!G.ok) return plainly();                               // lost while this frame waited
        resize(canvas, W, H);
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
    for (let p = await nextPicture(); p; p = await nextPicture()) {
      const { row, done } = await process(p);
      await done;
      results.frames.push(row);
    }
  } else {
    const delayMs = Number(q.get("delay") || 3) * tick / 90;
    results.delay_ms = delayMs;
    // warm-up (as the H3 bench): run 10 frames untimed
    const warm = Math.min(10, total);
    for (let i = 0; i < warm; i++) {
      const got = await nextPicture();
      if (!got) break;
      const p = await process(got);
      await p.done;
      if (p.draw) p.draw();
    }
    results.warmup_frames = warm;
    // a file can wait: play once every filter of the stream keeps up five times in a row (5 s at most)
    const tw = performance.now();
    for (const v of G.ok && last ? versions : []) {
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
      try {
        actx = await startAudio(src.audioConfig.sampleRate);
        audioBufs = await decodeAudio(actx, src.audio);
        results.audio = { sample_rate: actx.sampleRate, base_latency_s: actx.baseLatency,
                          output_latency_s: actx.outputLatency, decoded: audioBufs.length };
      } catch (e) { actx = null; log(`no sound: ${e.message}`); }  // the picture plays without it
    }
    results.visible_at_start = document.visibilityState === "visible";
    results.hidden_during_run = false;
    document.addEventListener("visibilitychange", () => { if (document.visibilityState !== "visible") results.hidden_during_run = true; });
    let got = await nextPicture();
    const ptsStart = got ? got.unit.pts : 0;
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
    for (; got; got = await nextPicture()) {
      const T = present(got.unit.pts);
      topUp();
      for (let wait = 1; wait > 0;) {                             // the sound goes on where pictures are missing
        wait = T - delayMs - performance.now();
        if (wait > 0) await new Promise((r) => setTimeout(r, Math.min(wait, 500)));
        if (wait > 500) topUp();
      }
      const p = await process(got);
      let ready = false;
      p.done.then(() => { ready = true; });
      const shown = new Promise((resolve) => {
        if (performance.now() > T) counts.late++;
        at(T, () => {
          try {
            const check = ready ? p.draw() : p.plainly(), now = performance.now();
            offsets.push(now - T);
            p.row.due = performance.timeOrigin + T; p.row.drawn = performance.timeOrigin + now;
            if (check) check();
          } catch (e) { errors.push(`drawing: ${e.stack}`); }
          resolve();
        });
      });
      inflight.push(shown);
      if (results.frames.length < 40000) results.frames.push(p.row);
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
  intake.close();
  results.decoding = intake.counts;
  results.errors = errors;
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
  let soundFrames = 0;
  const soundIntake = sound ? new SoundIntake((config, onError) => makeAudioDecoder(sctx, config, (pts, buffer) => {
    if (beeps) beeps.push(pts, buffer.getChannelData(0), buffer.sampleRate);
    sound.push(pts, buffer);
  }, onError), log) : null;
  const hear = (a) => {                                           // one AAC frame, as it arrives
    if (!sound || a.pts === null) return;
    if (!soundFrames++ && sctx.state !== "running") $("sound").textContent = "click the page for sound";
    soundIntake.feed(() => audioChunk(a), a.config, a.pts);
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
  const stream = res.body.getReader();
  const reader = new Reader(true);
  const arrived = [];
  let ended = false, wake = null, P0 = null, A0 = 0, lags = [];
  const notify = () => { if (wake) { const w = wake; wake = null; w(); } };
  const pause = () => new Promise((r) => { const t = setTimeout(notify, 250); wake = () => { clearTimeout(t); r(); }; });
  // The clock is set by one frame. If every frame of the last 2 s came later than the clock allows (that
  // one's timestamp was damaged, or the network became slower for good), it is set again.
  const onTime = (pts, now) => {
    lags.push({ now, lag: now - A0 - (pts - P0) / 90 });
    if (now - lags[0].now < 2000) return;
    const least = lags.reduce((m, x) => Math.min(m, x.lag), Infinity);
    if (least > bufferMs) { A0 += least; lags = []; results.clock_set_again = (results.clock_set_again || 0) + 1; }
    while (lags.length && now - lags[0].now >= 2000) lags.shift();
  };
  (async () => {
    for (;;) {
      const { value, done } = await stream.read();
      const now = performance.now(), place = P0 === null ? null : P0 + 90 * (now - A0);
      for (const x of done ? reader.flush(place) : reader.push(value, place)) {
        if (!x.video) { hear(x); continue; }
        if (x.hole) x.damaged = true;
        arrived.push(Object.assign(x, { arrival: now }));
        if (P0 !== null) onTime(x.pts, now);
      }
      if (done) { ended = true; notify(); return; }
      notify();
    }
  })().catch((e) => { log(`stream read: ${e.message}`); results.stream_error = e.message; ended = true; notify(); });
  // a viewer can come in at any place of the stream: the first picture is the next keyframe
  const since = performance.now();
  let first = null, passed = 0;
  while (!first) {
    if (!arrived.length && ended) throw new Error("the live stream ended before a picture that can be played");
    if (performance.now() - since > 5000) status("connected, but nothing that can be played has come yet; still waiting");
    if (!arrived.length) { await pause(); continue; }
    const unit = arrived.shift();
    if (playable(unit)) first = unit; else passed++;
  }
  const codec = codecString(first.data);
  const hw = q.get("decoder") === "hardware" ? "prefer-hardware" : "prefer-software";
  results.codec = codec; results.decoder = { rule: "fixed", hw };
  // The relay starts a viewer at the last keyframe, up to a GOP old, in one burst. The clock is
  // anchored to the newest frame of that burst (the live edge), not the keyframe: anchored to the
  // keyframe, playback stayed ~1 s behind live (2026-12-18). Frames older than the edge are still
  // decoded (later frames refer to them) and checked, but not shown.
  await new Promise((r) => setTimeout(r, 50));                    // let the burst be read
  const edge = arrived.length ? arrived[arrived.length - 1] : first;
  const start = edge.pts;
  P0 = edge.pts; A0 = edge.arrival;
  results.join = { keyframe_pts: first.pts, edge_pts: edge.pts, frames_before_edge: arrived.length, passed };
  const due = (pts) => A0 + (pts - P0) / 90 + bufferMs;            // performance time to show
  if (sound) sound.start(due);
  const intake = new Intake(newDecoder, decoderConfig(hw), { onPicture: notify, log });
  arrived.unshift(first);
  let flushed = false;
  const over = () => seconds && performance.now() - t0 > seconds * 1000;
  // the next decoded picture, or null at the end
  const nextPicture = async () => {
    for (;;) {
      if (over()) return null;
      while (arrived.length && intake.room()) intake.feed(arrived.shift());
      const p = intake.next();
      if (p) return p;
      if (!ended || arrived.length) { intake.check(); await pause(); } else if (flushed) return null;
      else { flushed = true; await intake.finish(); }
    }
  };
  const ringSize = Math.ceil(bufferMs / 33) + 4;
  let ring = null, ringOf = null, unreadable = 0;
  const trust = new Trust();
  if (G.ok) ctxgpu.configure({ device, format, alphaMode: "opaque" });
  const drawers = new Map();
  const counts = { filtered: 0, plain: 0, crc_mismatch: 0, unknown_version: 0, late: 0, busy: 0 };
  let n = 0, open = 0, newest = -1;                               // rows; waiting to be drawn; drawn last
  results.hidden_during_run = document.visibilityState !== "visible";
  document.addEventListener("visibilitychange", () => { if (document.visibilityState !== "visible") results.hidden_during_run = true; });
  if (navigator.wakeLock) navigator.wakeLock.request("screen").catch(() => {});   // a phone stays on
  const tell = () => status(`live: ${results.url}, buffer ${bufferMs} ms, ` +
    (G.ok ? gpu.vendor + " " + gpu.architecture : noFilter(G.why)));
  G.onStop = () => { results.stopped_at_frame = n; tell(); };
  tell();
  G.startTest();
  const t0 = performance.now();
  for (let p = await nextPicture(); p; p = await nextPicture()) {
    const { frame, unit, broken } = p, { own, tracked } = unit;
    const x = await takeFrame(frame, fail);
    const { W, H, buf, layout } = x;
    unreadable = buf ? 0 : unreadable + 1;
    if (x.never || unreadable >= 5) G.stop(UNREADABLE);
    let crcOk = null;
    if (own && buf) {
      crcOk = frameCrc(buf, layout, W, H) === own.crc;
      if (!crcOk) counts.crc_mismatch++;
      if (!knows(table, own.version)) counts.unknown_version++;
    }
    const trusted = trust.picture(unit.key, broken, crcOk, !!own && knows(table, own.version));
    const usable = !!buf && fits(W, H);
    const filterOn = !!(G.ok && usable && trusted && tracked && tracked.level !== OFF);
    counts[filterOn ? "filtered" : "plain"]++;
    const T = due(unit.pts);
    if (unit.pts < start) { if (x.bitmap) x.bitmap.close(); counts.skipped_at_join = (counts.skipped_at_join || 0) + 1; continue; }   // before the live edge
    const row = { n, pts: unit.pts, arrival: wall(unit.arrival), due: wall(T), broken: broken || undefined,
                  version: tracked ? tracked.version : null, level: tracked ? tracked.level : null,
                  message: !!own, crc_ok: crcOk, shown: filterOn ? "filter" : "plain" };
    // on the GPU: the picture into a buffer of the ring, to be drawn when it is due
    let drawer = null, ready = false;
    if (G.ok && usable && !G.behind()) {
      try {
        const f = filterOn ? await models.get(tracked.version) : await models.any();
        f.setFrame(W, H, layout);
        if (filterOn) f.setLevel(tracked.level);
        device.queue.writeBuffer(f.pix, 0, buf);
        if (ringOf !== `${W}x${H}`) {
          ringOf = `${W}x${H}`;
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
    if (performance.now() > T) { counts.late++; row.late = true; }
    open++;
    at(T, () => {
      open--;
      notify();
      if (row.n < newest) {                                        // a damaged timestamp put it behind later ones
        if (x.bitmap) x.bitmap.close();
        counts.overtaken = (counts.overtaken || 0) + 1;
        row.overtaken = true;
        return;
      }
      newest = row.n;
      try {
        let check = null;
        if (G.ok && ready) {
          resize(canvas, W, H);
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
      } catch (e) { errors.push(`drawing: ${e.stack}`); }
    });
    if (results.frames.length < 40000) results.frames.push(row);
    n++;
    while (open >= ringSize - 1) await pause();
  }
  while (open) await pause();
  try { await stream.cancel(); } catch (e) { /* ended */ }
  if (clock) clock.after = await compareClocks(wall);
  intake.close();
  if (soundIntake) soundIntake.close();
  if (sound && soundFrames) {
    results.sound = { config: { ...soundIntake.config, description: undefined }, decoder_errors: soundIntake.counts.decoder_errors, received: soundFrames, state: sctx.state,
                      sample_rate: sctx.sampleRate, base_latency_s: sctx.baseLatency,
                      output_latency_s: sctx.outputLatency, counts: sound.counts,
                      first_pts: sound.first, last_pts: sound.last, anchors: sound.anchors,
                      beeps: beeps ? beeps.starts : null };
  }
  if (sctx) await sctx.close();
  results.damage = { lost_packets: reader.demux.lost, ...reader.timeline.counts, ...intake.counts };
  results.errors = errors;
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

(q.get("live") ? liveMain() : main()).catch((e) => { status(`failed: ${e.message}`); log(e.stack); post(q.get("name") || "player_error", { error: String(e), stack: e.stack, errors }); });
