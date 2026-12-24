// The integer post-filter in WebGPU (docs/PLAN_hybrid.md, gates H2 and H3), and its phase-2
// forms (amendments 1b, 1b-2): the temporal filter, whose head also reads the previous decoded
// frame, and the 2x upscaler, which takes a half-size decoded frame and adds its correction to
// an exact integer bilinear upscale.
//
// Same arithmetic as src/nvc/hybrid/intfilter.py (int_forward_numpy): int8 activations packed
// four to a u32, dot4I8Packed sums, mulshift(sum, M, k) + C with 32-bit wrapping, an arithmetic
// shift by 8, clamps. The output must match the NumPy reference bit for bit.
//
// Input: one 8-bit 4:2:0 frame as bytes (I420, or NV12 with interleaved chroma).
// Output: the filtered I420 frame in a storage buffer (and optionally drawn to a canvas).

import { decode, fold } from "./correction.js";

const FRAC = 8;

// Blocked convolution: a workgroup covers TW x TH low-resolution positions; each thread
// computes PX horizontally adjacent positions x CG output channels, so every input word read
// from the shared tile is used CG times and every weight vector PX times.
let PX = 8, CG48 = 8;
let TW = 32, TH = 8;                 // tile; set by IntFilter options
export function setTile(w, h, px = 8, cg = 8) { TW = w; TH = h; PX = px; CG48 = cg; }
let WLOOP = null;                    // debugging only: limit the input-word loop
export function setWordLoop(n) { WLOOP = n; }

function blockSize(outCh) { return outCh === 48 ? CG48 : 8; }   // channels per thread

function convShader(inWords, outCh, mode, uniformWeights = false) {
  // mode: "head" (ReLU output, also the residual stream), "relu" (ReLU output), "add"
  // (residual add: updates the stream, writes its ReLU), "tail" (i32 corrections)
  const CG = blockSize(outCh), NG = outCh / CG, QW = TW / PX, PER = QW * TH, THREADS = PER * NG;
  const CW = CG / 4, OW = outCh / 4, TCOLS = TW + 2;
  const lines = [];
  for (let p = 0; p < PX; p++) for (let c = 0; c < CG; c++) lines.push(`var a${p}_${c}: i32 = 0;`);
  const decl = lines.join(" ");
  // inner loop over input words; the 3 x (PX + 2) input words of a word index are read once
  // and reused by all 9 taps
  const body = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < PX + 2; c++) {
    body.push(`let i${r}_${c} = tile[((qy + ${r}u) * ${TCOLS}u + qx * ${PX}u + ${c}u) * IW + w];`);
  }
  const comp = ["x", "y", "z", "w"];
  for (let tap = 0; tap < 9; tap++) {
    const r = Math.floor(tap / 3), c = tap % 3;
    for (let j = 0; j < CW; j++) body.push(`let w${tap}_${j} = wts[(${tap}u * IW + w) * ${OW}u + g * ${CW}u + ${j}u];`);
    for (let p = 0; p < PX; p++) for (let j = 0; j < CW; j++) for (let b = 0; b < 4; b++) {
      body.push(`a${p}_${4 * j + b} += dot4I8Packed(i${r}_${c + p}, w${tap}_${j}.${comp[b]});`);
    }
  }
  const store = [];
  store.push(`let L = dims.levels;
  let lvl = select(0u, dims.level, L > 1u);`);
  for (let p = 0; p < PX; p++) {
    store.push(`let gx${p} = wg.x * ${TW}u + qx * ${PX}u + ${p}u;
  let ok${p} = gx${p} < dims.lw && gy < dims.lh;
  let pos${p} = gy * dims.lw + gx${p};`);
  }
  for (let j = 0; j < CW; j++) {
    store.push(`{ let o = g * ${CG}u + ${4 * j}u;
    let qi = lvl * OC + o;
    let m = vec4<i32>(qp[qi], qp[qi + 1u], qp[qi + 2u], qp[qi + 3u]);
    let ki = L * OC + qi;
    let k = vec4<i32>(qp[ki], qp[ki + 1u], qp[ki + 2u], qp[ki + 3u]);
    let ci = 2u * L * OC + qi;
    let c = vec4<i32>(qp[ci], qp[ci + 1u], qp[ci + 2u], qp[ci + 3u]);`);
    for (let p = 0; p < PX; p++) {
      const acc = [0, 1, 2, 3].map((b) => `a${p}_${4 * j + b}`);
      const v = `vec4<i32>(mulshift(${acc[0]}, m.x, k.x), mulshift(${acc[1]}, m.y, k.y), mulshift(${acc[2]}, m.z, k.z), mulshift(${acc[3]}, m.w, k.w)) + c`;
      const word = `pos${p} * ${OW}u + g * ${CW}u + ${j}u`;
      if (mode === "tail") {
        store.push(`if (ok${p}) { let v = ${v}; let b = pos${p} * ${outCh}u + o; dst[b] = v.x; dst[b + 1u] = v.y; dst[b + 2u] = v.z; dst[b + 3u] = v.w; }`);
      } else if (mode === "add") {
        store.push(`if (ok${p}) { let nv = clamp(unpack4xI8(hold[${word}]) + ((${v}) >> vec4<u32>(${FRAC}u)), vec4<i32>(-128), vec4<i32>(127));
      hres[${word}] = pack4xI8(nv);
      dst[${word}] = pack4xI8(max(nv, vec4<i32>(0))); }`);
      } else {
        store.push(`if (ok${p}) { let nv = clamp((${v}) >> vec4<u32>(${FRAC}u), vec4<i32>(0), vec4<i32>(127));
      dst[${word}] = pack4xI8(nv);${mode === "head" ? ` hres[${word}] = pack4xI8(nv);` : ""} }`);
      }
    }
    store.push("}");
  }
  return /* wgsl */ `
requires packed_4x8_integer_dot_product;
struct Dims { lw: u32, lh: u32, level: u32, levels: u32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
${uniformWeights ? `@group(0) @binding(1) var<uniform> wts: array<vec4<u32>, ${9 * inWords * outCh / 4}>;` : "@group(0) @binding(1) var<storage, read> wts: array<vec4<u32>>;"}
@group(0) @binding(2) var<storage, read> qp: array<i32>;
@group(0) @binding(3) var<storage, read_write> dst: array<${mode === "tail" ? "i32" : "u32"}>;
@group(0) @binding(4) var<uniform> dims: Dims;
${mode === "head" || mode === "add" ? "@group(0) @binding(5) var<storage, read_write> hres: array<u32>;" : ""}
${mode === "add" ? "@group(0) @binding(6) var<storage, read> hold: array<u32>;   // the stream before this block" : ""}
const IW: u32 = ${inWords}u;
const OC: u32 = ${outCh}u;
var<workgroup> tile: array<u32, ${TCOLS * (TH + 2) * inWords}>;

fn mulshift(a: i32, m: i32, k: i32) -> i32 {
  let hi = (a >> 16u) * m;
  let lo = (a & 0xFFFF) * m;
  if (k >= 16) { return (hi + (lo >> 16u)) >> u32(k - 16); }
  return (hi << u32(16 - k)) + (lo >> u32(k));
}

@compute @workgroup_size(${THREADS})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let x0 = i32(wg.x * ${TW}u) - 1;
  let y0 = i32(wg.y * ${TH}u) - 1;
  for (var e = li; e < ${TCOLS * (TH + 2)}u; e += ${THREADS}u) {
    let ty = i32(e / ${TCOLS}u) + y0;
    let tx = i32(e % ${TCOLS}u) + x0;
    if (ty >= 0 && tx >= 0 && ty < i32(dims.lh) && tx < i32(dims.lw)) {
      let s = (u32(ty) * dims.lw + u32(tx)) * IW;
      for (var w = 0u; w < IW; w++) { tile[e * IW + w] = src[s + w]; }
    } else {
      // outside the frame: the head sees pixel 0 (-128), other layers 0
      for (var w = 0u; w < IW; w++) { tile[e * IW + w] = ${mode === "head" ? "0x80808080u" : "0u"}; }
    }
  }
  workgroupBarrier();
  let g = li / ${PER}u;
  let q = li % ${PER}u;
  let qx = q % ${QW}u;
  let qy = q / ${QW}u;
  let gy = wg.y * ${TH}u + qy;
  ${decl}
  for (var w = 0u; w < ${WLOOP === null ? "IW" : `${WLOOP}u`}; w++) {
    ${body.join("\n    ")}
  }
  ${store.join("\n  ")}
}`;
}

// weights [o][tap][word] (as exported) -> [tap][word][o] so a vec4 load gives 4 output channels
function reorderWeights(words, outCh, inWords) {
  const out = new Uint32Array(words.length);
  for (let o = 0; o < outCh; o++) for (let t = 0; t < 9; t++) for (let w = 0; w < inWords; w++) {
    out[(t * inWords + w) * outCh + o] = words[(o * 9 + t) * inWords + w];
  }
  return out;
}

// pixels -> packed int8 planes at 1/4 resolution (24 channels, 6 words per position; the
// temporal filter keeps 12 words per position: this frame's 6, then the previous frame's 6)
const packShader = (stride) => /* wgsl */ `
requires packed_4x8_integer_dot_product;
struct Frame { w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> pix: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> f: Frame;

fn byteAt(i: u32) -> i32 { return i32((pix[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu); }
fn lumaAt(y: u32, x: u32) -> i32 { return byteAt(min(y, f.h - 1u) * f.ystride + min(x, f.w - 1u)); }
fn chromaAt(plane: u32, y: u32, x: u32) -> i32 {
  let cy = min(y, f.h / 2u - 1u);
  let cx = min(x, f.w / 2u - 1u);
  if (f.nv12 == 1u) { return byteAt(f.coff + cy * f.cstride + cx * 2u + plane); }
  return byteAt(select(f.coff, f.voff, plane == 1u) + cy * f.cstride + cx);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= f.lw || gid.y >= f.lh) { return; }
  var c: array<i32, 24>;
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) { c[i * 4u + j] = lumaAt(gid.y * 4u + i, gid.x * 4u + j) - 128; }
  }
  for (var i = 0u; i < 2u; i++) {
    for (var j = 0u; j < 2u; j++) {
      c[16u + i * 2u + j] = chromaAt(0u, gid.y * 2u + i, gid.x * 2u + j) - 128;
      c[20u + i * 2u + j] = chromaAt(1u, gid.y * 2u + i, gid.x * 2u + j) - 128;
    }
  }
  let pos = gid.y * f.lw + gid.x;
  for (var g = 0u; g < 6u; g++) {
    dst[pos * ${stride}u + g] = pack4xI8(vec4<i32>(c[g * 4u], c[g * 4u + 1u], c[g * 4u + 2u], c[g * 4u + 3u]));
  }
}`;

// temporal filter: this frame's packed words become the previous frame's (words 0..5 -> 6..11)
const SHIFT_SHADER = /* wgsl */ `
struct Frame { w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }
@group(0) @binding(0) var<storage, read_write> x: array<u32>;
@group(0) @binding(1) var<uniform> f: Frame;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= f.lw * f.lh * 6u) { return; }
  let pos = i / 6u;
  let g = i % 6u;
  x[pos * 12u + 6u + g] = x[pos * 12u + g];
}`;

// upscaler: the half-size frame -> 6 packed int8 channels per position (its luma unshuffled by
// 2, then U and V), padded to 2 words; positions are 4x4 blocks of the full-size output
const UP_PACK_SHADER = /* wgsl */ `
requires packed_4x8_integer_dot_product;
struct Frame { w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> pix: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> f: Frame;
fn byteAt(i: u32) -> i32 { return i32((pix[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu); }
fn lumaAt(y: u32, x: u32) -> i32 { return byteAt(y * f.ystride + x); }
fn chromaAt(plane: u32, y: u32, x: u32) -> i32 {
  if (f.nv12 == 1u) { return byteAt(f.coff + y * f.cstride + x * 2u + plane); }
  return byteAt(select(f.coff, f.voff, plane == 1u) + y * f.cstride + x);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= f.lw || gid.y >= f.lh) { return; }
  let y = gid.y * 2u;
  let x = gid.x * 2u;
  let pos = gid.y * f.lw + gid.x;
  dst[pos * 2u] = pack4xI8(vec4<i32>(lumaAt(y, x), lumaAt(y, x + 1u), lumaAt(y + 1u, x), lumaAt(y + 1u, x + 1u)) - vec4<i32>(128));
  dst[pos * 2u + 1u] = pack4xI8(vec4<i32>(chromaAt(0u, gid.y, gid.x) - 128, chromaAt(1u, gid.y, gid.x) - 128, 0, 0));
}`;

// upscaler: corrections + the exact integer bilinear 2x upscale of the half-size frame
// ((9a + 3b + 3c + d + 8) >> 4, edges replicated) -> full-size I420 bytes
const UP_COMPOSE_SHADER = /* wgsl */ `
struct Frame { w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> pix: array<u32>;
@group(0) @binding(1) var<storage, read> corr: array<i32>;
@group(0) @binding(2) var<storage, read_write> outp: array<u32>;
@group(0) @binding(3) var<uniform> f: Frame;
fn byteAt(i: u32) -> i32 { return i32((pix[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu); }
// plane 0 luma (iw x ih), 1 U, 2 V (iw/2 x ih/2), at a clamped position
fn src(plane: u32, y: i32, x: i32) -> i32 {
  var pw = f.iw;
  var ph = f.ih;
  if (plane > 0u) { pw = f.iw / 2u; ph = f.ih / 2u; }
  let cy = u32(clamp(y, 0, i32(ph) - 1));
  let cx = u32(clamp(x, 0, i32(pw) - 1));
  if (plane == 0u) { return byteAt(cy * f.ystride + cx); }
  if (f.nv12 == 1u) { return byteAt(f.coff + cy * f.cstride + cx * 2u + plane - 1u); }
  return byteAt(select(f.coff, f.voff, plane == 2u) + cy * f.cstride + cx);
}
fn bilinear(plane: u32, y: u32, x: u32) -> i32 {
  let i = i32(y / 2u);
  let j = i32(x / 2u);
  let vi = select(i + 1, i - 1, (y & 1u) == 0u);
  let vj = select(j + 1, j - 1, (x & 1u) == 0u);
  return (9 * src(plane, i, j) + 3 * src(plane, vi, j) + 3 * src(plane, i, vj) + src(plane, vi, vj) + 8) >> 4u;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let yWords = f.w * f.h / 4u;
  let cWords = (f.w / 2u) * (f.h / 2u) / 4u;
  let i = gid.x;
  if (i >= yWords + 2u * cWords) { return; }
  var word = 0u;
  for (var b = 0u; b < 4u; b++) {
    var p: i32;
    var ch: u32;
    var pos: u32;
    if (i < yWords) {
      let e = i * 4u + b;
      let y = e / f.w;
      let x = e % f.w;
      p = bilinear(0u, y, x);
      ch = (y % 4u) * 4u + (x % 4u);
      pos = (y / 4u) * f.lw + x / 4u;
    } else {
      let plane = (i - yWords) / cWords;
      let e = ((i - yWords) % cWords) * 4u + b;
      let cw = f.w / 2u;
      let y = e / cw;
      let x = e % cw;
      p = bilinear(1u + plane, y, x);
      ch = 16u + plane * 4u + (y % 2u) * 2u + (x % 2u);
      pos = (y / 2u) * f.lw + x / 2u;
    }
    let v = clamp(((p << ${FRAC}u) + corr[pos * 24u + ch] + ${1 << (FRAC - 1)}) >> ${FRAC}u, 0, 255);
    word |= u32(v) << (b * 8u);
  }
  outp[i] = word;
}`;

// corrections + decoded pixels -> filtered I420 bytes, one thread per output u32 word
const COMPOSE_SHADER = /* wgsl */ `
struct Frame { w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> pix: array<u32>;
@group(0) @binding(1) var<storage, read> corr: array<i32>;
@group(0) @binding(2) var<storage, read_write> outp: array<u32>;
@group(0) @binding(3) var<uniform> f: Frame;

fn byteAt(i: u32) -> i32 { return i32((pix[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let yWords = f.w * f.h / 4u;
  let cWords = (f.w / 2u) * (f.h / 2u) / 4u;
  let i = gid.x;
  if (i >= yWords + 2u * cWords) { return; }
  var word = 0u;
  for (var b = 0u; b < 4u; b++) {
    var p: i32;
    var ch: u32;
    var pos: u32;
    if (i < yWords) {
      let e = i * 4u + b;
      let y = e / f.w;
      let x = e % f.w;
      p = byteAt(y * f.ystride + x);
      ch = (y % 4u) * 4u + (x % 4u);
      pos = (y / 4u) * f.lw + x / 4u;
    } else {
      let plane = (i - yWords) / cWords;
      let e = ((i - yWords) % cWords) * 4u + b;
      let cw = f.w / 2u;
      let y = e / cw;
      let x = e % cw;
      if (f.nv12 == 1u) { p = byteAt(f.coff + y * f.cstride + x * 2u + plane); }
      else { p = byteAt(select(f.coff, f.voff, plane == 1u) + y * f.cstride + x); }
      ch = 16u + plane * 4u + (y % 2u) * 2u + (x % 2u);
      pos = (y / 2u) * f.lw + x / 2u;
    }
    let v = clamp(((p << ${FRAC}u) + corr[pos * 24u + ch] + ${1 << (FRAC - 1)}) >> ${FRAC}u, 0, 255);
    word |= u32(v) << (b * 8u);
  }
  outp[i] = word;
}`;

// filtered I420 in a storage buffer -> RGB on a canvas (BT.709, limited range)
const DRAW_SHADER = /* wgsl */ `
struct Frame { w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> img: array<u32>;
@group(0) @binding(1) var<uniform> f: Frame;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = array(vec2<f32>(-1.0, -3.0), vec2<f32>(-1.0, 1.0), vec2<f32>(3.0, 1.0));
  return vec4<f32>(p[i], 0.0, 1.0);
}
fn byteAt(i: u32) -> f32 { return f32((img[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu); }
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let x = u32(pos.x);
  let y = u32(pos.y);
  let cw = f.w / 2u;
  let ysz = f.w * f.h;
  let csz = cw * (f.h / 2u);
  let Y = (byteAt(y * f.w + x) - 16.0) / 219.0;
  let U = (byteAt(ysz + (y / 2u) * cw + x / 2u) - 128.0) / 224.0;
  let V = (byteAt(ysz + csz + (y / 2u) * cw + x / 2u) - 128.0) / 224.0;
  let r = Y + 1.5748 * V;
  let g = Y - 0.1873 * U - 0.4681 * V;
  let b = Y + 1.8556 * U;
  return vec4<f32>(clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}`;

export class IntFilter {
  static async create(device, modelUrl, options = {}) {
    const meta = await (await fetch(`${modelUrl}/filter.json`)).json();
    const bin = await (await fetch(`${modelUrl}/filter.bin`)).arrayBuffer();
    return new IntFilter(device, meta, bin, options);
  }

  constructor(device, meta, bin, options = {}) {
    this.device = device;
    this.uniformWeights = options.uniformWeights ?? false;
    if (options.tile) setTile(...options.tile);
    this.tile = [TW, TH];
    this.meta = meta;
    this.kind = meta.config.up ? "up" : meta.config.temporal ? "temporal" : "filter";
    this.usage = this.uniformWeights ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE;
    this.layers = meta.layers.map((L) => {
      const wts = this.buffer(reorderWeights(new Uint32Array(bin, L.w_offset, L.w_words), L.out_ch, L.in_words), this.usage);
      const qp = this.buffer(new Int32Array(bin, L.q_offset, L.q_words), GPUBufferUsage.STORAGE);
      const module = device.createShaderModule({ code: convShader(L.in_words, L.out_ch, L.mode, this.uniformWeights) });
      const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
      return { ...L, wts, qp, pipeline };
    });
    const mk = (code) => device.createComputePipeline({
      layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
    this.pack = mk(this.kind === "up" ? UP_PACK_SHADER : packShader(this.kind === "temporal" ? 12 : 6));
    this.compose = mk(this.kind === "up" ? UP_COMPOSE_SHADER : COMPOSE_SHADER);
    if (this.kind === "temporal") this.shift = mk(SHIFT_SHADER);
    this.size = null;
    // corrections of the last layer (`fits`, `setLevel`): a second set of its weights and multipliers
    this.units = options.units || null;                 // whole numbers, one per feature and the constant
    if (this.units) {
      const L = meta.layers[meta.layers.length - 1];
      this.tail = { w: new Int8Array(bin, L.w_offset, 4 * L.w_words), qp: new Int32Array(bin, L.q_offset, L.q_words),
                    wts: this.buffer(new Uint32Array(L.w_words), this.usage), qpb: this.buffer(new Int32Array(L.q_words), GPUBufferUsage.STORAGE) };
    }
    this.folded = { data: null, layer: null };          // the correction asked for last, and its layer
    this.loaded = null;                                 // the correction in the second set
    this.corrected = false;                             // the next frame uses it
  }

  // Whether the filter can use this coded correction (null: none, always)
  fits(data) {
    if (!data) return true;
    if (this.folded.data !== data) {
      this.folded = { data, layer: null };
      try { if (this.units) this.folded.layer = fold(this.tail.w, this.tail.qp, decode(data, this.units.length - 1), this.units); } catch (e) { /* not for this filter */ }
    }
    return this.folded.layer !== null;
  }

  buffer(array, usage) {
    const buf = this.device.createBuffer({ size: Math.max(16, array.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buf, 0, array);
    return buf;
  }

  // Allocate per-size buffers for decoded frames of w x h. layout: {nv12, ystride, cstride,
  // coff, voff, bytes}. The upscaler's output is 2w x 2h (outW, outH).
  setFrame(w, h, layout) {
    const d = this.device;
    const up = this.kind === "up";
    if (up && (w % 2 || h % 2)) throw new Error("the upscaler needs a half-size frame with even sides");
    const W = up ? 2 * w : w, H = up ? 2 * h : h;
    const lw = Math.ceil(W / 4), lh = Math.ceil(H / 4);
    const key = `${w}x${h}:${JSON.stringify(layout)}`;
    if (this.size === key) return;
    this.size = key;
    this.w = W; this.h = H; this.lw = lw; this.lh = lh;
    this.outW = W; this.outH = H;
    this.fresh = true;                   // the temporal filter's previous frame is not set yet
    // the buffers of another picture size; work already submitted still finishes
    for (const b of [this.pix, this.x, this.a, this.b, this.h0, this.h1, this.corr, this.out]) if (b) b.destroy();
    const S = GPUBufferUsage.STORAGE;
    this.pix = d.createBuffer({ size: Math.ceil(layout.bytes / 4) * 4, usage: S | GPUBufferUsage.COPY_DST });
    const words = lw * lh * 12;
    const xWords = up ? 2 : this.kind === "temporal" ? 12 : 6;
    this.x = d.createBuffer({ size: lw * lh * xWords * 4, usage: S });
    this.a = d.createBuffer({ size: words * 4, usage: S });
    this.b = d.createBuffer({ size: words * 4, usage: S });
    // the residual stream ping-pongs between two buffers, so an add layer reads one and writes
    // the other (a buffer read and written in the same pass is much slower on Intel)
    this.h0 = d.createBuffer({ size: words * 4, usage: S });
    this.h1 = d.createBuffer({ size: words * 4, usage: S });
    this.corr = d.createBuffer({ size: lw * lh * 24 * 4, usage: S | GPUBufferUsage.COPY_DST });   // cleared for "off"
    this.outBytes = W * H * 3 / 2;
    this.out = d.createBuffer({ size: this.outBytes, usage: S | GPUBufferUsage.COPY_SRC });
    const frame = new Uint32Array([W, H, lw, lh, layout.nv12 ? 1 : 0, layout.ystride, layout.cstride, layout.coff, layout.voff, w, h, 0]);
    this.frameU = this.buffer(frame, GPUBufferUsage.UNIFORM);
    this.dims = this.meta.layers.map((L) => this.buffer(new Uint32Array([lw, lh, 0, L.levels]), GPUBufferUsage.UNIFORM));
    const bg = (p, entries) => d.createBindGroup({ layout: p.getBindGroupLayout(0),
      entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.packBG = bg(this.pack, [this.pix, this.x, this.frameU]);
    if (this.shift) this.shiftBG = bg(this.shift, [this.x, this.frameU]);
    // ping-pong: head reads x; body0 reads relu(h) = a; body1 reads r = b; ...
    let cur = this.x;
    let hcur = this.h0;
    this.layerBGs = this.layers.map((L, i) => {
      let dst;
      if (L.mode === "tail") dst = this.corr;
      else if (L.mode === "relu") dst = this.b;      // r
      else dst = this.a;                              // head / add: relu(h)
      // a block's first convolution reads the residual stream h itself (signed), as the float
      // filter does; the tail reads relu(h), written by the last residual add. Auto layouts drop
      // unused bindings, so each mode binds only what it uses.
      let entries;
      if (L.mode === "head") entries = [cur, L.wts, L.qp, dst, this.dims[i], hcur];
      else if (L.mode === "relu") entries = [hcur, L.wts, L.qp, dst, this.dims[i]];
      else if (L.mode === "add") {
        const next = hcur === this.h0 ? this.h1 : this.h0;
        entries = [cur, L.wts, L.qp, dst, this.dims[i], next, hcur];
        hcur = next;
      } else entries = [cur, L.wts, L.qp, dst, this.dims[i]];
      const g = bg(L.pipeline, entries);
      if (L.mode === "tail" && this.units) this.tailBG = bg(L.pipeline, [cur, this.tail.wts, this.tail.qpb, dst, this.dims[i]]);
      cur = dst;
      return g;
    });
    this.composeBG = bg(this.compose, [this.pix, this.corr, this.out, this.frameU]);
  }

  // For the next frames: the level, and the coded correction of the last layer if there is one (`fits`).
  // Work already submitted keeps the weights it had.
  setLevel(level, data = null) {
    if (data && !this.fits(data)) throw new Error("this correction does not fit the filter");
    if (data && this.loaded !== data) {
      const { w, qp } = this.folded.layer, L = this.layers[this.layers.length - 1];
      this.device.queue.writeBuffer(this.tail.wts, 0, reorderWeights(new Uint32Array(w.buffer), L.out_ch, L.in_words));
      this.device.queue.writeBuffer(this.tail.qpb, 0, qp);
      this.loaded = data;
    }
    this.corrected = data !== null;
    this.meta.layers.forEach((L, i) => {
      if (L.levels > 1) this.device.queue.writeBuffer(this.dims[i], 8, new Uint32Array([level]));
    });
  }

  // Encode the filter for the frame already in this.pix. Temporal filter: `prevIsSelf` at the
  // first frame and at IDR frames (the previous frame is then the frame itself); otherwise the
  // previous call's frame is the previous frame in display order. `off` (level 15): no network,
  // the corrections are cleared and only the compose pass runs, so the output is the decoded
  // frame itself ((p << 8) + 0 + 128) >> 8 = p (the upscaler's: its integer bilinear upscale);
  // the temporal filter's previous-frame words still advance.
  encode(encoder, { prevIsSelf = false, off = false } = {}) {
    if (off) encoder.clearBuffer(this.corr);
    const pass = encoder.beginComputePass();
    const shift = () => {
      pass.setPipeline(this.shift);
      pass.setBindGroup(0, this.shiftBG);
      pass.dispatchWorkgroups(Math.ceil(this.lw * this.lh * 6 / 64));
    };
    const self = prevIsSelf || this.fresh;
    this.fresh = false;
    if (this.shift && !self) shift();                 // the last frame becomes the previous one
    pass.setPipeline(this.pack);
    pass.setBindGroup(0, this.packBG);
    pass.dispatchWorkgroups(Math.ceil(this.lw / 8), Math.ceil(this.lh / 8));
    if (this.shift && self) shift();                  // the previous frame is this one
    if (!off) {
      this.layers.forEach((L, i) => {
        pass.setPipeline(L.pipeline);
        pass.setBindGroup(0, this.corrected && L.mode === "tail" ? this.tailBG : this.layerBGs[i]);
        pass.dispatchWorkgroups(Math.ceil(this.lw / this.tile[0]), Math.ceil(this.lh / this.tile[1]));
      });
    }
    pass.setPipeline(this.compose);
    pass.setBindGroup(0, this.composeBG);
    pass.dispatchWorkgroups(Math.ceil(this.outBytes / 4 / 64));
    pass.end();
  }

  // A drawing pipeline for a canvas context, drawing the filtered frame in `buffer` (by default
  // this.out; the player keeps a ring of output copies so a frame can be shown at its own time)
  // The render pipeline is compiled once per canvas format (a ring of 13 buffers took 13 shader
  // compilations, about 3 s on the Intel GPU, at the start of a live stream).
  drawer(context, format, buffer = this.out) {
    const d = this.device;
    if (!this.drawPipelines) this.drawPipelines = new Map();
    if (!this.drawPipelines.has(format)) {
      const module = d.createShaderModule({ code: DRAW_SHADER });
      this.drawPipelines.set(format, d.createRenderPipeline({ layout: "auto",
        vertex: { module, entryPoint: "vs" }, fragment: { module, entryPoint: "fs", targets: [{ format }] } }));
    }
    const pipeline = this.drawPipelines.get(format);
    const group = d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer } }, { binding: 1, resource: { buffer: this.frameU } }] });
    return (encoder) => {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(),
        loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(3);
      pass.end();
    };
  }
}

// Split an Annex B H.264 stream into access units: [{data: Uint8Array, key: bool}]
export function accessUnits(bytes) {
  const starts = [];
  for (let i = 0; i + 2 < bytes.length; i++) {
    if (bytes[i] === 0 && bytes[i + 1] === 0 && bytes[i + 2] === 1) { starts.push(i + 3); i += 2; }
  }
  const nals = starts.map((s, k) => {
    let end = k + 1 < starts.length ? starts[k + 1] - 3 : bytes.length;
    while (end > s && bytes[end - 1] === 0) end--;
    return { s, end, type: bytes[s] & 31, firstMb0: (bytes[s + 1] & 0x80) !== 0 };
  });
  const units = [];
  let cur = [], key = false, hasSlice = false;
  const flush = () => {
    if (!cur.length) return;
    const size = cur.reduce((n, x) => n + 4 + x.end - x.s, 0);
    const data = new Uint8Array(size);
    let o = 0;
    for (const x of cur) { data.set([0, 0, 0, 1], o); data.set(bytes.subarray(x.s, x.end), o + 4); o += 4 + x.end - x.s; }
    units.push({ data, key });
    cur = []; key = false; hasSlice = false;
  };
  for (const n of nals) {
    const isSlice = n.type === 1 || n.type === 5;
    // a new access unit starts at an AUD, SPS, PPS or SEI after a slice, or a slice with first_mb_in_slice == 0
    if (hasSlice && ((isSlice && n.firstMb0) || [6, 7, 8, 9].includes(n.type))) flush();
    cur.push(n);
    if (n.type === 5) key = true;
    if (isSlice) hasSlice = true;
  }
  flush();
  return units;
}

export function codecString(bytes) {
  for (let i = 0; i + 7 < bytes.length; i++) {
    if (bytes[i] === 0 && bytes[i + 1] === 0 && bytes[i + 2] === 1 && (bytes[i + 3] & 31) === 7) {
      const hex = (v) => v.toString(16).padStart(2, "0");
      return `avc1.${hex(bytes[i + 4])}${hex(bytes[i + 5])}${hex(bytes[i + 6])}`;
    }
  }
  throw new Error("no SPS");
}

// The shader generators, so that another host (the Python sender, src/nvc/hybrid/wgpu_filter.py)
// can check it runs exactly the player's WGSL (tests/test_hybrid_wgpu.py). Not used by the page.
export const shaderSources = { convShader, packShader, COMPOSE_SHADER, SHIFT_SHADER, UP_PACK_SHADER,
                               UP_COMPOSE_SHADER, tile: () => ({ TW, TH, PX, CG48 }) };
