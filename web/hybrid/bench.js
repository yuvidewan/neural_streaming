// Bench page for the WebGPU integer filter (docs/PLAN_hybrid.md, amendment 1a).
//
//   bench.html?mode=speed&stream=/scratch/h3_720p.264&seconds=60&paced=1&name=N
//     Gate H3: WebCodecs decode -> integer filter -> canvas, frames shown at 30 frames/s;
//     a frame is dropped if its filtered picture is not ready by its display time.
//     paced=0 measures throughput instead.
//   bench.html?mode=verify&list=/scratch/verify.json&name=N
//     Gate H2: decode each listed stream, filter frame f at level f % 15, and report the
//     SHA-256 of every decoded frame and every filtered frame (both as I420 bytes).
// Common: &model=model (folder with filter.json/.bin), &power=high-performance|low-power,
// &hw=prefer-hardware|prefer-software. Results are POSTed to /result?name=N.
// Speed only: &model=auto is the player's filter rule (decision 2a): the light filter
// (&light=, default model_light) for decoded pictures 720 lines high or less, the full filter
// (&full=, default model_full) above; &decoder=probe is its decoder rule (decision 2b).

import { IntFilter, accessUnits, codecString } from "./filter.js";

const q = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const log = (s) => { $("log").textContent += s + "\n"; };
const status = (s) => { $("status").textContent = s; };

async function post(name, body) {
  await fetch(`/result?name=${encodeURIComponent(name)}`, { method: "POST", body: JSON.stringify(body) });
}

async function setup() {
  if (!navigator.gpu) throw new Error("no WebGPU");
  if (!navigator.gpu.wgslLanguageFeatures.has("packed_4x8_integer_dot_product")) throw new Error("no packed 4x8 dot product");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: q.get("power") || "high-performance" });
  const device = await adapter.requestDevice();
  device.addEventListener("uncapturederror", (e) => log(`GPU error: ${e.error.message}`));
  const info = adapter.info || {};
  return { device, gpu: { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description } };
}

async function loadFilter(device, folder) {
  const filter = await IntFilter.create(device, folder);
  return { filter, model: { folder, sha256: filter.meta.sha256, channels: filter.meta.config.channels, kind: filter.kind } };
}

// The player's filter rule (docs/PLAN_hybrid.md, decision 2a): the light filter when the decoded
// picture is 720 lines high or less, the full filter above. model=<folder> fixes the model instead.
function pickModel(height) {
  const m = q.get("model") || "model";
  if (m !== "auto") return { folder: m, rule: "fixed" };
  return { folder: height <= 720 ? (q.get("light") || "model_light") : (q.get("full") || "model_full"),
           rule: "auto: light filter for 720 lines or less" };
}

function frameLayout(frame, planes, bytes) {
  const nv12 = frame.format === "NV12";
  if (!nv12 && frame.format !== "I420") throw new Error(`frame format ${frame.format}`);
  return { nv12, ystride: planes[0].stride, cstride: planes[1].stride, coff: planes[1].offset,
           voff: nv12 ? 0 : planes[2].offset, bytes };
}

async function readFrame(frame) {
  const size = Math.ceil(frame.allocationSize() / 4) * 4;
  const buf = new Uint8Array(size);
  const planes = await frame.copyTo(buf);
  return { buf, planes };
}

function i420(buf, layout, w, h) {
  const out = new Uint8Array(w * h * 3 / 2);
  for (let y = 0; y < h; y++) out.set(buf.subarray(y * layout.ystride, y * layout.ystride + w), y * w);
  const cw = w / 2, ch = h / 2;
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      if (layout.nv12) {
        out[w * h + y * cw + x] = buf[layout.coff + y * layout.cstride + 2 * x];
        out[w * h + cw * ch + y * cw + x] = buf[layout.coff + y * layout.cstride + 2 * x + 1];
      } else {
        out[w * h + y * cw + x] = buf[layout.coff + y * layout.cstride + x];
        out[w * h + cw * ch + y * cw + x] = buf[layout.voff + y * layout.cstride + x];
      }
    }
  }
  return out;
}

async function sha(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

function makeDecoder(bytes, onFrame, hw = null) {
  const codec = codecString(bytes);
  const decoder = new VideoDecoder({ output: onFrame, error: (e) => { log(`decode error: ${e.message}`); } });
  decoder.configure({ codec, hardwareAcceleration: hw || q.get("hw") || "prefer-hardware", optimizeForLatency: true });
  return { decoder, codec };
}

// The player's decoder rule (docs/PLAN_hybrid.md, decision 2b): at start-up decode the first 30
// frames both ways, each frame copied to the GPU as soon as it comes out (open frames stall a
// hardware decoder), and keep the decoder with the shorter time per frame, decode and copy
// included.
async function probeDecoder(bytes, units, device) {
  const times = {};
  const n = Math.min(30, units.length);
  for (const hw of ["prefer-hardware", "prefer-software"]) {
    const queue = [];
    const { decoder } = makeDecoder(bytes, (f) => queue.push(f), hw);
    let gpuBuf = null, i = 0, done = 0, flushed = false;
    const t0 = performance.now();
    while (done < n) {
      while (i < n && decoder.decodeQueueSize < 2 && queue.length < 2) {
        decoder.decode(new EncodedVideoChunk({ type: units[i].key ? "key" : "delta", timestamp: i, data: units[i].data }));
        i++;
      }
      if (i === n && !flushed) { flushed = true; decoder.flush(); }
      if (!queue.length) { await new Promise((r) => setTimeout(r, 1)); continue; }
      const f = queue.shift();
      const { buf } = await readFrame(f);
      f.close();
      if (!gpuBuf) gpuBuf = device.createBuffer({ size: buf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(gpuBuf, 0, buf);
      await device.queue.onSubmittedWorkDone();
      done++;
    }
    times[hw] = { frames: n, ms_per_frame: (performance.now() - t0) / n };
    decoder.close();
    gpuBuf?.destroy();
  }
  const pick = times["prefer-software"].ms_per_frame < times["prefer-hardware"].ms_per_frame ? "prefer-software" : "prefer-hardware";
  return { pick, times };
}

async function speed() {
  const { device, gpu } = await setup();
  const name = q.get("name") || "speed";
  const seconds = Number(q.get("seconds") || 60);
  const paced = q.get("paced") !== "0";
  const fps = Number(q.get("fps") || 30);
  const bytes = new Uint8Array(await (await fetch(q.get("stream"))).arrayBuffer());
  const stream = { url: q.get("stream"), bytes: bytes.length, sha256: await sha(bytes) };
  const units = accessUnits(bytes);
  const ready = [];
  // decoder: "probe" (the player's rule), or a fixed choice through hw=
  const probe = q.get("decoder") === "probe" ? await probeDecoder(bytes, units, device) : null;
  const { decoder, codec } = makeDecoder(bytes, (f) => ready.push(f), probe?.pick);
  const keyTs = new Set();           // IDR frames: the temporal filter's previous frame is itself
  let next = 0;
  const feed = () => {
    while (decoder.decodeQueueSize < 4 && ready.length < 6) {
      const u = units[next % units.length];
      const ts = Math.round(next * 1e6 / fps);
      if (u.key) keyTs.add(ts);
      decoder.decode(new EncodedVideoChunk({ type: u.key ? "key" : "delta", timestamp: ts, data: u.data }));
      next++;
    }
  };
  const waitFrame = async () => {
    for (;;) { feed(); if (ready.length) return ready.shift(); await new Promise((r) => setTimeout(r, 1)); }
  };
  const canvas = $("view");
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  let draw = null;
  const level = Number(q.get("level") || 6);
  const results = { gpu, codec, stream, units: units.length, paced, fps, seconds, level, frames: 0, dropped: 0, latency_ms: [],
                    decoder: probe ? { rule: "probe", ...probe } : { rule: "fixed", hw: q.get("hw") || "prefer-hardware" } };
  // warm-up: pick the model from the first frame's size, compile pipelines on it
  let first = await waitFrame();
  const W = first.displayWidth, H = first.displayHeight;
  const pick = pickModel(H);
  const { filter, model } = await loadFilter(device, pick.folder);
  results.model = { ...model, rule: pick.rule };
  const scale = filter.kind === "up" ? 2 : 1;          // the upscaler shows a 2x frame
  canvas.width = scale * W; canvas.height = scale * H;
  ctx.configure({ device, format, alphaMode: "opaque" });
  results.kind = filter.kind;
  results.size = [scale * W, scale * H];
  results.decoded_size = [W, H];
  results.format = first.format;
  // A player overlaps work: while the GPU filters one frame, the next is copied in. Frames are
  // shown with a fixed delay of `delay` frame times after they arrive; a frame is dropped if
  // its filtered picture is not ready by then. `inflight` frames may be on the GPU at once.
  const delay = Number(q.get("delay") || 3);
  const inflightMax = Number(q.get("inflight") || 2);
  results.delay_frames = delay;
  results.inflight = inflightMax;
  const submit = async (frame) => {
    const { buf, planes } = await readFrame(frame);
    filter.setFrame(W, H, frameLayout(frame, planes, buf.byteLength));
    if (!draw) { draw = filter.drawer(ctx, format); filter.setLevel(level); }
    const prevIsSelf = keyTs.has(frame.timestamp);
    frame.close();
    device.queue.writeBuffer(filter.pix, 0, buf);
    const enc = device.createCommandEncoder();
    filter.encode(enc, { prevIsSelf });
    draw(enc);
    device.queue.submit([enc.finish()]);
    // wrapped so that awaiting submit() waits for the copy and submission, not the GPU
    return { done: device.queue.onSubmittedWorkDone().then(() => performance.now()) };
  };
  await (await submit(first)).done;
  for (let i = 0; i < 10; i++) await (await submit(await waitFrame())).done;
  await device.queue.onSubmittedWorkDone();
  status(`${paced ? "paced" : "unpaced"} run: ${W}x${H} for ${seconds} s on ${gpu.vendor} ${gpu.architecture}`);
  const period = 1000 / fps;
  // a hidden page has its timers throttled, so a run that was hidden at any point is not valid
  results.visible_at_start = document.visibilityState === "visible";
  results.hidden_during_run = false;
  const onHide = () => { if (document.visibilityState !== "visible") results.hidden_during_run = true; };
  document.addEventListener("visibilitychange", onHide);
  const t0 = performance.now();
  const total = Math.round(seconds * fps);
  const inflight = [];
  const settle = async () => {
    const x = inflight.shift();
    const done = await x.done;
    results.latency_ms.push(done - x.start);
    results.frames++;
    if (paced && done > x.slot + delay * period) results.dropped++;
  };
  for (let i = 0; i < total; i++) {
    const slot = t0 + i * period;
    if (paced) { const wait = slot - performance.now(); if (wait > 0) await new Promise((r) => setTimeout(r, wait)); }
    const start = performance.now();
    inflight.push({ slot, start, done: (await submit(await waitFrame())).done });
    while (inflight.length >= inflightMax) await settle();
    if (!paced && performance.now() - t0 > seconds * 1000) break;
  }
  while (inflight.length) await settle();
  document.removeEventListener("visibilitychange", onHide);
  const elapsed = (performance.now() - t0) / 1000;
  const lat = [...results.latency_ms].sort((a, b) => a - b);
  results.elapsed_s = elapsed;
  results.throughput_fps = results.frames / elapsed;
  results.dropped_pct = 100 * results.dropped / results.frames;
  results.latency_median_ms = lat[Math.floor(lat.length / 2)];
  results.latency_p95_ms = lat[Math.floor(lat.length * 0.95)];
  results.latency_max_ms = lat[lat.length - 1];
  delete results.latency_ms;
  results.user_agent = navigator.userAgent;
  log(JSON.stringify(results, null, 1));
  await post(name, results);
  status(`done: ${results.throughput_fps.toFixed(1)} frames/s, ${results.dropped_pct.toFixed(2)}% dropped`);
}

async function verify() {
  const { device, gpu } = await setup();
  const { filter, model } = await loadFilter(device, q.get("model") || "model");
  const name = q.get("name") || "verify";
  const list = await (await fetch(q.get("list"))).json();
  const results = { gpu, kind: filter.kind, model, streams: {} };
  let readback = null;
  for (const item of list.streams) {
    const bytes = new Uint8Array(await (await fetch(item.url)).arrayBuffer());
    // decode with back-pressure: hardware decoders stall if too many frames stay open
    const queue = [];
    const { decoder } = makeDecoder(bytes, (fr) => queue.push(fr));
    const units = accessUnits(bytes);
    const keyTs = new Set();
    let ui = 0, flushed = false;
    const nextFrame = async () => {
      for (;;) {
        while (ui < units.length && decoder.decodeQueueSize < 4 && queue.length < 4) {
          const u = units[ui];
          if (u.key) keyTs.add(ui * 33333);
          decoder.decode(new EncodedVideoChunk({ type: u.key ? "key" : "delta", timestamp: ui * 33333, data: u.data }));
          ui++;
        }
        if (ui === units.length && !flushed) { flushed = true; decoder.flush(); }
        if (queue.length) return queue.shift();
        await new Promise((r) => setTimeout(r, 1));
      }
    };
    const rows = [];
    for (let f = 0; f < item.frames; f++) {
      const frame = await nextFrame();
      const W = frame.displayWidth, H = frame.displayHeight;
      const { buf, planes } = await readFrame(frame);
      const layout = frameLayout(frame, planes, buf.byteLength);
      const prevIsSelf = f === 0 || keyTs.has(frame.timestamp);
      frame.close();
      filter.setFrame(W, H, layout);
      if (!readback || readback.size !== filter.outBytes) {
        readback = device.createBuffer({ size: filter.outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      const level = f % 15;
      filter.setLevel(level);
      device.queue.writeBuffer(filter.pix, 0, buf);
      const enc = device.createCommandEncoder();
      filter.encode(enc, { prevIsSelf });
      enc.copyBufferToBuffer(filter.out, 0, readback, 0, filter.outBytes);
      device.queue.submit([enc.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const out = new Uint8Array(readback.getMappedRange().slice(0));
      readback.unmap();
      rows.push({ level, in: await sha(i420(buf, layout, W, H)), out: await sha(out) });
    }
    decoder.close();
    results.streams[item.key] = rows;
    status(`verified ${item.key}: ${rows.length} frames`);
  }
  log(`done: ${Object.keys(results.streams).length} streams`);
  await post(name, results);
  status("done");
}

(q.get("mode") === "verify" ? verify() : speed()).catch((e) => { status(`failed: ${e.message}`); log(e.stack); post(q.get("name") || "error", { error: String(e), stack: e.stack }); });
