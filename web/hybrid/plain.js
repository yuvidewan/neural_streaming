// The normal picture when the filter cannot run (docs/PLAN_hybrid.md, 2026-12-24).
//
// Gpu opens WebGPU and keeps whether it can be used: `ok`, and in plain words `why` not. It stops
// being ok for good when the filter fails to start, a GPU error shows up (what the GPU draws after
// one cannot be trusted) or the device is lost (driver reset). PlainScreen then draws the decoded
// pictures on a canvas of its own, since a canvas that belongs to WebGPU cannot be given back.
// `fail` is a test switch that causes one of these cases on purpose:
//   webgpu | adapter | device | filter | frames | lost:SECONDS

export class Gpu {
  constructor() {
    this.device = null; this.info = null; this.ok = false; this.why = null;
    this.onStop = null;                               // told `why` when it stops being ok
    this.pending = new Set();
  }

  stop(why) {
    if (this.why !== null) return;
    this.ok = false; this.why = why;
    for (const done of [...this.pending]) done();
    if (this.onStop) this.onStop(why);
  }

  // Two frames still in work: the filter does not keep up just now, and giving it one more would only
  // make the queue longer. The Intel chip often needs ~110 ms a frame, not 16, for the first two
  // seconds of filtering (its driver, 2026-12-24), and ~350 ms for the very first one.
  behind() { return this.pending.size >= 2; }

  // when the work submitted so far is done, or the GPU has stopped (a lost device may never answer)
  finished() {
    return new Promise((resolve) => {
      const done = () => { this.pending.delete(done); resolve(); };
      if (!this.ok) { resolve(); return; }
      this.pending.add(done);
      this.device.queue.onSubmittedWorkDone().then(done, done);
    });
  }

  static async open({ power = "high-performance", fail = "" } = {}) {
    const g = new Gpu();
    if (!navigator.gpu || fail === "webgpu") { g.stop("this browser has no WebGPU"); return g; }
    const features = navigator.gpu.wgslLanguageFeatures;
    if (!features || !features.has("packed_4x8_integer_dot_product")) { g.stop("this browser's WebGPU is too old"); return g; }
    let adapter = null;
    try { adapter = fail === "adapter" ? null : await navigator.gpu.requestAdapter({ powerPreference: power }); } catch (e) { /* none */ }
    if (!adapter) { g.stop("the browser offers no graphics chip"); return g; }
    try {
      if (fail === "device") throw new Error("test");
      g.device = await adapter.requestDevice();
    } catch (e) { g.stop(`the graphics chip did not start: ${e.message}`); return g; }
    const ai = adapter.info || {};
    g.info = { vendor: ai.vendor, architecture: ai.architecture };
    g.ok = true;
    g.device.lost.then((e) => g.stop(`the graphics driver stopped (${e.reason || "unknown"})`));
    g.device.addEventListener("uncapturederror", (e) => g.stop(`a graphics error: ${e.error.message}`));
    g.fail = fail;
    return g;
  }

  // Run `start` (loading and first use of the filter); any error in it means no filter
  async tryStart(start) {
    if (!this.ok) return;
    const kinds = ["validation", "out-of-memory", "internal"];
    for (const k of kinds) this.device.pushErrorScope(k);
    let error = null;
    try {
      if (this.fail === "filter") {
        this.device.createComputePipeline({ layout: "auto", compute: { module: this.device.createShaderModule({ code: "broken" }) } });
      }
      await start();
    } catch (e) { error = e; }
    for (const k of kinds) {
      try { error = (await this.device.popErrorScope()) || error; } catch (e) { error = error || e; }
    }
    if (error) this.stop(`the filter did not start: ${error.message}`);
  }

  // test: lose the device `lost:SECONDS` after this call
  startTest() {
    const m = /^lost:([0-9.]+)$/.exec(this.fail || "");
    if (m && this.device) setTimeout(() => { this.lostAt = performance.timeOrigin + performance.now(); this.device.destroy(); }, 1000 * Number(m[1]));
  }
}

// The colours the filter's own drawing uses (filter.js, DRAW_SHADER): BT.709, limited range.
const COLOURS = { primaries: "bt709", transfer: "iec61966-2-1", matrix: "bt709", fullRange: false };

// The decoded bytes (as VideoFrame.copyTo gave them) as something a 2D canvas draws
export function pictureOf(buf, layout, w, h) {
  const planes = layout.nv12
    ? [{ offset: 0, stride: layout.ystride }, { offset: layout.coff, stride: layout.cstride }]
    : [{ offset: 0, stride: layout.ystride }, { offset: layout.coff, stride: layout.cstride }, { offset: layout.voff, stride: layout.cstride }];
  return new VideoFrame(buf, { format: layout.nv12 ? "NV12" : "I420", codedWidth: w, codedHeight: h,
                               timestamp: 0, layout: planes, colorSpace: COLOURS });
}

// The same conversion done here, into RGBA pixels (a Uint32Array of w x h): fixed point, 16 bits
const FIX = 65536, OFF = 512;
const CLAMP = new Uint8ClampedArray(1536).map((_, i) => i - OFF);
const table = (scale, zero) => new Int32Array(256).map((_, i) => Math.round((i - zero) * scale * 255 * FIX));
const LUMA = table(1 / 219, 16).map((x) => x + FIX / 2 + OFF * FIX);
const RV = table(1.5748 / 224, 128), GU = table(-0.1873 / 224, 128), GV = table(-0.4681 / 224, 128), BU = table(1.8556 / 224, 128);

export function toPixels(buf, layout, w, h, out) {
  const step = layout.nv12 ? 2 : 1, vfrom = layout.nv12 ? layout.coff + 1 : layout.voff;
  for (let y = 0; y < h; y++) {
    const c = (y >> 1) * layout.cstride;
    let i = y * layout.ystride, o = y * w, u = layout.coff + c, v = vfrom + c;
    for (let x = 0; x < w; x += 2, u += step, v += step) {
      const U = buf[u], V = buf[v], r = RV[V], g = GU[U] + GV[V], b = BU[U];
      let Y = LUMA[buf[i++]];
      out[o++] = CLAMP[(Y + r) >> 16] | CLAMP[(Y + g) >> 16] << 8 | CLAMP[(Y + b) >> 16] << 16 | 0xff000000;
      if (x + 1 === w) break;
      Y = LUMA[buf[i++]];
      out[o++] = CLAMP[(Y + r) >> 16] | CLAMP[(Y + g) >> 16] << 8 | CLAMP[(Y + b) >> 16] << 16 | 0xff000000;
    }
  }
}

// Whether the browser converts a strong blue correctly. Chrome without a graphics chip does not:
// its blue is up to 12 of 255 off (measured 2026-12-24, Chrome 159).
function browserColoursAreRight() {
  const w = 16, layout = { nv12: false, ystride: w, cstride: w / 2, coff: w * w, voff: w * w * 5 / 4 };
  const buf = new Uint8Array(w * w * 3 / 2).fill(32, 0, w * w).fill(240, w * w, w * w * 5 / 4).fill(118, w * w * 5 / 4);
  const right = new Uint32Array(w * w);
  toPixels(buf, layout, w, w, right);
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = w;
  const ctx = canvas.getContext("2d", { alpha: false });
  const picture = pictureOf(buf, layout, w, w);
  ctx.drawImage(picture, 0, 0);
  picture.close();
  const got = ctx.getImageData(8, 8, 1, 1).data;
  return [0, 1, 2].every((k) => Math.abs(got[k] - (right[0] >> (8 * k) & 255)) <= 2);
}

export class PlainScreen {
  constructor(view) {
    this.view = view; this.image = null; this.used = false;
    this.canvas = document.createElement("canvas");
    this.canvas.id = "plain";
    this.canvas.style.display = "none";
    view.after(this.canvas);
    this.ctx = this.canvas.getContext("2d", { alpha: false });
    this.own = !browserColoursAreRight();
  }

  // draws the decoded bytes or, where the page could not read them, the browser's `bitmap` of the frame
  draw({ bitmap, buf, layout, W: w, H: h }) {
    this.used = true;
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; this.image = null; }
    if (this.own && !bitmap) {
      if (!this.image) this.image = this.ctx.createImageData(w, h);
      toPixels(buf, layout, w, h, new Uint32Array(this.image.data.buffer));
      this.ctx.putImageData(this.image, 0, 0);
    } else {
      const picture = bitmap || pictureOf(buf, layout, w, h);
      this.ctx.drawImage(picture, 0, 0, w, h);
      picture.close();
    }
    this.view.style.display = "none";
    this.canvas.style.display = "";
  }

  // back to the filter's own canvas
  hide() {
    this.canvas.style.display = "none";
    this.view.style.display = "";
  }
}

// Limited-range YUV to RGB (0..255), kr and kb of the matrix
function rgb(y, u, v, kr, kb) {
  const Y = (y - 16) / 219, U = (u - 128) / 224, V = (v - 128) / 224, kg = 1 - kr - kb;
  const c = [Y + 2 * (1 - kr) * V, Y - 2 * kb * (1 - kb) / kg * U - 2 * kr * (1 - kr) / kg * V, Y + 2 * (1 - kb) * U];
  return c.map((x) => 255 * Math.min(1, Math.max(0, x)));
}

// Test: how far `shown` (RGBA bytes, w x h) is from the decoded frame: the mean difference of 8x8
// block averages, one block in every 32x32, by BT.709 and, as a control, by BT.601
export function pictureError(shown, buf, layout, w, h) {
  const sum = { bt709: 0, bt601: 0 };
  let blocks = 0;
  for (let by = 8; by + 8 <= h; by += 32) for (let bx = 8; bx + 8 <= w; bx += 32) {
    const a = [0, 0, 0], b = [0, 0, 0], c = [0, 0, 0];
    for (let y = by; y < by + 8; y++) for (let x = bx; x < bx + 8; x++) {
      const i = 4 * (y * w + x), cy = y >> 1, cx = x >> 1;
      const Y = buf[y * layout.ystride + x];
      const U = layout.nv12 ? buf[layout.coff + cy * layout.cstride + 2 * cx] : buf[layout.coff + cy * layout.cstride + cx];
      const V = layout.nv12 ? buf[layout.coff + cy * layout.cstride + 2 * cx + 1] : buf[layout.voff + cy * layout.cstride + cx];
      const p = rgb(Y, U, V, 0.2126, 0.0722), q = rgb(Y, U, V, 0.299, 0.114);
      for (let k = 0; k < 3; k++) { a[k] += shown[i + k]; b[k] += p[k]; c[k] += q[k]; }
    }
    for (let k = 0; k < 3; k++) { sum.bt709 += Math.abs(a[k] - b[k]) / 192; sum.bt601 += Math.abs(a[k] - c[k]) / 192; }
    blocks++;
  }
  return { bt709: sum.bt709 / blocks, bt601: sum.bt601 / blocks };
}
