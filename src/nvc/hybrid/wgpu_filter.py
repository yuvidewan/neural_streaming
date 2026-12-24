"""The player's WebGPU integer filter, run from Python with wgpu (wgpu-native), for the sender
(docs/PLAN_hybrid.md, gate H6).

The shader generators below are a line-for-line port of web/hybrid/filter.js (`convShader`,
`packShader`, `COMPOSE_SHADER`, the same tile sizes), and tests/test_hybrid_wgpu.py checks that
they produce the very same WGSL text as the player, so the sender runs the player's code. The
host side follows `IntFilter.setFrame` and `encode` (the same buffers, ping-pong and dispatch
order). The model comes from the player's own files (web/hybrid/<model>/filter.json, .bin).

For the sender's rule, one submission filters a decoded frame at up to `slots` levels (the input
is packed once) and a second shader sums the squared errors of each candidate and of the
decoded frame ("off") against the source per plane on the GPU, so only those sums come back.
Spatial filters only (the kept filters); frames are tight I420.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import wgpu

FRAC = 8
PX, CG48, TW, TH = 8, 8, 32, 8          # web/hybrid/filter.js defaults
LEVEL_SLOTS = 3                         # the sender rule tries at most three levels


def block_size(out_ch: int) -> int:
    return CG48 if out_ch == 48 else 8


def conv_shader(in_words: int, out_ch: int, mode: str, uniform_weights: bool = False) -> str:
    """`convShader` of filter.js."""
    CG = block_size(out_ch)
    NG, QW = out_ch // CG, TW // PX
    PER = QW * TH
    THREADS = PER * NG
    CW, OW, TCOLS = CG // 4, out_ch // 4, TW + 2
    decl = " ".join(f"var a{p}_{c}: i32 = 0;" for p in range(PX) for c in range(CG))
    body = []
    for r in range(3):
        for c in range(PX + 2):
            body.append(f"let i{r}_{c} = tile[((qy + {r}u) * {TCOLS}u + qx * {PX}u + {c}u) * IW + w];")
    comp = ["x", "y", "z", "w"]
    for tap in range(9):
        r, c = tap // 3, tap % 3
        for j in range(CW):
            body.append(f"let w{tap}_{j} = wts[({tap}u * IW + w) * {OW}u + g * {CW}u + {j}u];")
        for p in range(PX):
            for j in range(CW):
                for b in range(4):
                    body.append(f"a{p}_{4 * j + b} += dot4I8Packed(i{r}_{c + p}, w{tap}_{j}.{comp[b]});")
    store = ["let L = dims.levels;\n  let lvl = select(0u, dims.level, L > 1u);"]
    for p in range(PX):
        store.append(f"let gx{p} = wg.x * {TW}u + qx * {PX}u + {p}u;\n"
                     f"  let ok{p} = gx{p} < dims.lw && gy < dims.lh;\n"
                     f"  let pos{p} = gy * dims.lw + gx{p};")
    for j in range(CW):
        store.append(f"{{ let o = g * {CG}u + {4 * j}u;\n"
                     "    let qi = lvl * OC + o;\n"
                     "    let m = vec4<i32>(qp[qi], qp[qi + 1u], qp[qi + 2u], qp[qi + 3u]);\n"
                     "    let ki = L * OC + qi;\n"
                     "    let k = vec4<i32>(qp[ki], qp[ki + 1u], qp[ki + 2u], qp[ki + 3u]);\n"
                     "    let ci = 2u * L * OC + qi;\n"
                     "    let c = vec4<i32>(qp[ci], qp[ci + 1u], qp[ci + 2u], qp[ci + 3u]);")
        for p in range(PX):
            acc = [f"a{p}_{4 * j + b}" for b in range(4)]
            v = (f"vec4<i32>(mulshift({acc[0]}, m.x, k.x), mulshift({acc[1]}, m.y, k.y), "
                 f"mulshift({acc[2]}, m.z, k.z), mulshift({acc[3]}, m.w, k.w)) + c")
            word = f"pos{p} * {OW}u + g * {CW}u + {j}u"
            if mode == "tail":
                store.append(f"if (ok{p}) {{ let v = {v}; let b = pos{p} * {out_ch}u + o; dst[b] = v.x; "
                             f"dst[b + 1u] = v.y; dst[b + 2u] = v.z; dst[b + 3u] = v.w; }}")
            elif mode == "add":
                store.append(f"if (ok{p}) {{ let nv = clamp(unpack4xI8(hold[{word}]) + (({v}) >> vec4<u32>({FRAC}u)), "
                             f"vec4<i32>(-128), vec4<i32>(127));\n"
                             f"      hres[{word}] = pack4xI8(nv);\n"
                             f"      dst[{word}] = pack4xI8(max(nv, vec4<i32>(0))); }}")
            else:
                extra = f" hres[{word}] = pack4xI8(nv);" if mode == "head" else ""
                store.append(f"if (ok{p}) {{ let nv = clamp(({v}) >> vec4<u32>({FRAC}u), vec4<i32>(0), vec4<i32>(127));\n"
                             f"      dst[{word}] = pack4xI8(nv);{extra} }}")
        store.append("}")
    wts = (f"@group(0) @binding(1) var<uniform> wts: array<vec4<u32>, {9 * in_words * out_ch // 4}>;"
           if uniform_weights else "@group(0) @binding(1) var<storage, read> wts: array<vec4<u32>>;")
    dst_t = "i32" if mode == "tail" else "u32"
    hres = "@group(0) @binding(5) var<storage, read_write> hres: array<u32>;" if mode in ("head", "add") else ""
    hold = ("@group(0) @binding(6) var<storage, read> hold: array<u32>;   // the stream before this block"
            if mode == "add" else "")
    pad = "0x80808080u" if mode == "head" else "0u"
    nl4 = "\n    "
    nl2 = "\n  "
    return f"""
requires packed_4x8_integer_dot_product;
struct Dims {{ lw: u32, lh: u32, level: u32, levels: u32 }}
@group(0) @binding(0) var<storage, read> src: array<u32>;
{wts}
@group(0) @binding(2) var<storage, read> qp: array<i32>;
@group(0) @binding(3) var<storage, read_write> dst: array<{dst_t}>;
@group(0) @binding(4) var<uniform> dims: Dims;
{hres}
{hold}
const IW: u32 = {in_words}u;
const OC: u32 = {out_ch}u;
var<workgroup> tile: array<u32, {TCOLS * (TH + 2) * in_words}>;

fn mulshift(a: i32, m: i32, k: i32) -> i32 {{
  let hi = (a >> 16u) * m;
  let lo = (a & 0xFFFF) * m;
  if (k >= 16) {{ return (hi + (lo >> 16u)) >> u32(k - 16); }}
  return (hi << u32(16 - k)) + (lo >> u32(k));
}}

@compute @workgroup_size({THREADS})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  let x0 = i32(wg.x * {TW}u) - 1;
  let y0 = i32(wg.y * {TH}u) - 1;
  for (var e = li; e < {TCOLS * (TH + 2)}u; e += {THREADS}u) {{
    let ty = i32(e / {TCOLS}u) + y0;
    let tx = i32(e % {TCOLS}u) + x0;
    if (ty >= 0 && tx >= 0 && ty < i32(dims.lh) && tx < i32(dims.lw)) {{
      let s = (u32(ty) * dims.lw + u32(tx)) * IW;
      for (var w = 0u; w < IW; w++) {{ tile[e * IW + w] = src[s + w]; }}
    }} else {{
      // outside the frame: the head sees pixel 0 (-128), other layers 0
      for (var w = 0u; w < IW; w++) {{ tile[e * IW + w] = {pad}; }}
    }}
  }}
  workgroupBarrier();
  let g = li / {PER}u;
  let q = li % {PER}u;
  let qx = q % {QW}u;
  let qy = q / {QW}u;
  let gy = wg.y * {TH}u + qy;
  {decl}
  for (var w = 0u; w < IW; w++) {{
    {nl4.join(body)}
  }}
  {nl2.join(store)}
}}"""


def pack_shader(stride: int) -> str:
    """`packShader` of filter.js."""
    return f"""
requires packed_4x8_integer_dot_product;
struct Frame {{ w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }}
@group(0) @binding(0) var<storage, read> pix: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> f: Frame;

fn byteAt(i: u32) -> i32 {{ return i32((pix[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu); }}
fn lumaAt(y: u32, x: u32) -> i32 {{ return byteAt(min(y, f.h - 1u) * f.ystride + min(x, f.w - 1u)); }}
fn chromaAt(plane: u32, y: u32, x: u32) -> i32 {{
  let cy = min(y, f.h / 2u - 1u);
  let cx = min(x, f.w / 2u - 1u);
  if (f.nv12 == 1u) {{ return byteAt(f.coff + cy * f.cstride + cx * 2u + plane); }}
  return byteAt(select(f.coff, f.voff, plane == 1u) + cy * f.cstride + cx);
}}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  if (gid.x >= f.lw || gid.y >= f.lh) {{ return; }}
  var c: array<i32, 24>;
  for (var i = 0u; i < 4u; i++) {{
    for (var j = 0u; j < 4u; j++) {{ c[i * 4u + j] = lumaAt(gid.y * 4u + i, gid.x * 4u + j) - 128; }}
  }}
  for (var i = 0u; i < 2u; i++) {{
    for (var j = 0u; j < 2u; j++) {{
      c[16u + i * 2u + j] = chromaAt(0u, gid.y * 2u + i, gid.x * 2u + j) - 128;
      c[20u + i * 2u + j] = chromaAt(1u, gid.y * 2u + i, gid.x * 2u + j) - 128;
    }}
  }}
  let pos = gid.y * f.lw + gid.x;
  for (var g = 0u; g < 6u; g++) {{
    dst[pos * {stride}u + g] = pack4xI8(vec4<i32>(c[g * 4u], c[g * 4u + 1u], c[g * 4u + 2u], c[g * 4u + 3u]));
  }}
}}"""


COMPOSE_SHADER = f"""
struct Frame {{ w: u32, h: u32, lw: u32, lh: u32, nv12: u32, ystride: u32, cstride: u32, coff: u32, voff: u32, iw: u32, ih: u32, pad: u32 }}
@group(0) @binding(0) var<storage, read> pix: array<u32>;
@group(0) @binding(1) var<storage, read> corr: array<i32>;
@group(0) @binding(2) var<storage, read_write> outp: array<u32>;
@group(0) @binding(3) var<uniform> f: Frame;

fn byteAt(i: u32) -> i32 {{ return i32((pix[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu); }}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  let yWords = f.w * f.h / 4u;
  let cWords = (f.w / 2u) * (f.h / 2u) / 4u;
  let i = gid.x;
  if (i >= yWords + 2u * cWords) {{ return; }}
  var word = 0u;
  for (var b = 0u; b < 4u; b++) {{
    var p: i32;
    var ch: u32;
    var pos: u32;
    if (i < yWords) {{
      let e = i * 4u + b;
      let y = e / f.w;
      let x = e % f.w;
      p = byteAt(y * f.ystride + x);
      ch = (y % 4u) * 4u + (x % 4u);
      pos = (y / 4u) * f.lw + x / 4u;
    }} else {{
      let plane = (i - yWords) / cWords;
      let e = ((i - yWords) % cWords) * 4u + b;
      let cw = f.w / 2u;
      let y = e / cw;
      let x = e % cw;
      if (f.nv12 == 1u) {{ p = byteAt(f.coff + y * f.cstride + x * 2u + plane); }}
      else {{ p = byteAt(select(f.coff, f.voff, plane == 1u) + y * f.cstride + x); }}
      ch = 16u + plane * 4u + (y % 2u) * 2u + (x % 2u);
      pos = (y / 2u) * f.lw + x / 2u;
    }}
    let v = clamp(((p << {FRAC}u) + corr[pos * 24u + ch] + {1 << (FRAC - 1)}) >> {FRAC}u, 0, 255);
    word |= u32(v) << (b * 8u);
  }}
  outp[i] = word;
}}"""

# the sender's scoring (not in the player): squared error of one I420 frame against another,
# summed per plane within each workgroup of 256 words (at most 256 * 4 * 255^2 < 2^32)
SSE_SHADER = """
struct P { yw: u32, cw: u32, total: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> part: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> acc: array<vec4<u32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wg: vec3<u32>) {
  let i = gid.x;
  var s = vec4<u32>(0u);
  if (i < p.total) {
    let x = a[i];
    let y = b[i];
    var e = 0u;
    for (var k = 0u; k < 4u; k++) {
      let d = i32((x >> (8u * k)) & 0xFFu) - i32((y >> (8u * k)) & 0xFFu);
      e += u32(d * d);
    }
    if (i < p.yw) { s.x = e; } else if (i < p.yw + p.cw) { s.y = e; } else { s.z = e; }
  }
  acc[li] = s;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (li < st) { acc[li] = acc[li] + acc[li + st]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    part[wg.x * 3u] = acc[0].x;
    part[wg.x * 3u + 1u] = acc[0].y;
    part[wg.x * 3u + 2u] = acc[0].z;
  }
}"""


def sums_shader(features: int) -> str:
    """The sender's sums for a correction (not in the player; docs/PLAN_more_savings.md, step 2):
    with a the `features` of the last layer (0..127) and r what the filtered picture still misses
    (original - decoded - corrections, in 1/256), over all positions: a a^T (lower triangle),
    a r^T, sum a, sum r, and sum r^2 in 1/16. A workgroup sums 64 positions exactly in 32 bits; the
    totals are kept in two halves (low 16 bits, the rest), so nothing overflows."""
    F, IW = features, features // 4
    pairs = F * (F + 1) // 2
    return f"""
requires packed_4x8_integer_dot_product;
struct Dims {{ lw: u32, lh: u32, level: u32, levels: u32 }}
@group(0) @binding(0) var<storage, read> feat: array<u32>;
@group(0) @binding(1) var<storage, read> dec: array<u32>;
@group(0) @binding(2) var<storage, read> org: array<u32>;
@group(0) @binding(3) var<storage, read> corr: array<i32>;
@group(0) @binding(4) var<storage, read_write> sums: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> dims: Dims;
var<workgroup> fa: array<u32, {F * 16}>;
var<workgroup> rr: array<i32, {24 * 64}>;

fn signedByte(word: u32, b: u32) -> i32 {{ return i32(word << (24u - 8u * b)) >> 24u; }}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  let base = wg.x * 64u;
  let total = dims.lw * dims.lh;
  if (li < {F}u) {{
    for (var w = 0u; w < 16u; w++) {{
      var word = 0u;
      for (var b = 0u; b < 4u; b++) {{
        let pos = base + w * 4u + b;
        if (pos < total) {{ word |= ((feat[pos * {IW}u + (li >> 2u)] >> (8u * (li & 3u))) & 0xFFu) << (8u * b); }}
      }}
      fa[li * 16u + w] = word;
    }}
  }}
  if (li < 24u) {{
    for (var p = 0u; p < 64u; p++) {{
      let pos = base + p;
      var r = 0;
      if (pos < total) {{
        let at = pos * 6u + (li >> 2u);
        r = (signedByte(org[at], li & 3u) - signedByte(dec[at], li & 3u)) * 256 - corr[pos * 24u + li];
      }}
      rr[li * 64u + p] = clamp(r, -131071, 131071);
    }}
  }}
  workgroupBarrier();
  for (var k = li; k < {pairs + 24 * F + F + 48}u; k += 64u) {{
    var v = 0;
    if (k < {pairs}u) {{
      var i = u32((sqrt(f32(8u * k + 1u)) - 1.0) * 0.5);
      while (i * (i + 1u) / 2u > k) {{ i--; }}
      while ((i + 1u) * (i + 2u) / 2u <= k) {{ i++; }}
      let j = k - i * (i + 1u) / 2u;
      for (var w = 0u; w < 16u; w++) {{ v += dot4I8Packed(fa[i * 16u + w], fa[j * 16u + w]); }}
    }} else if (k < {pairs + 24 * F}u) {{
      let m = k - {pairs}u;
      let i = m / 24u;
      let o = m % 24u;
      for (var p = 0u; p < 64u; p++) {{ v += signedByte(fa[i * 16u + (p >> 2u)], p & 3u) * rr[o * 64u + p]; }}
    }} else if (k < {pairs + 25 * F}u) {{
      let i = k - {pairs + 24 * F}u;
      for (var w = 0u; w < 16u; w++) {{ v += dot4I8Packed(fa[i * 16u + w], 0x01010101u); }}
    }} else if (k < {pairs + 25 * F + 24}u) {{
      let o = k - {pairs + 25 * F}u;
      for (var p = 0u; p < 64u; p++) {{ v += rr[o * 64u + p]; }}
    }} else {{
      let o = k - {pairs + 25 * F + 24}u;
      for (var p = 0u; p < 64u; p++) {{ let r = clamp((rr[o * 64u + p] + 8) >> 4u, -4095, 4095); v += r * r; }}
    }}
    atomicAdd(&sums[2u * k], u32(v) & 0xFFFFu);
    atomicAdd(&sums[2u * k + 1u], u32(v >> 16u));
  }}
}}"""


def read_sums(raw: np.ndarray, features: int, positions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """The buffer of `sums_shader` as `correction.Stats.add` takes it (g, b, e, n)."""
    F, pairs = features, features * (features + 1) // 2
    v = raw[0::2].astype(np.int64) + (raw[1::2].view(np.int32).astype(np.int64) << 16)
    v = v.astype(np.float64)
    g, b = np.zeros((F + 1, F + 1)), np.zeros((F + 1, 24))
    i, j = np.tril_indices(F)
    g[i, j] = g[j, i] = v[:pairs]
    b[:F] = v[pairs:pairs + 24 * F].reshape(F, 24) / 256
    g[F, :F] = g[:F, F] = v[pairs + 24 * F:pairs + 25 * F]
    g[F, F] = positions
    b[F] = v[pairs + 25 * F:pairs + 25 * F + 24] / 256
    return g, b, v[pairs + 25 * F + 24:pairs + 25 * F + 48] / 256, positions


def tail_tables(meta: dict, blob: bytes) -> dict[str, np.ndarray]:
    """The last layer as `correction.fold` takes it, from the player's files."""
    L = meta["layers"][-1]
    w = np.frombuffer(blob, np.int8, 4 * L["w_words"], L["w_offset"]).reshape(24, 9, -1)
    qp = np.frombuffer(blob, np.int32, L["q_words"], L["q_offset"]).reshape(3, 24)
    return {"w": w.transpose(0, 2, 1).reshape(24, -1, 3, 3), "M": qp[0], "k": qp[1], "C": qp[2]}


def tail_buffers(layer: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(weights, multipliers) of a last layer as the shader reads them."""
    w = np.asarray(layer["w"], np.int8).reshape(24, -1, 9)
    words = np.ascontiguousarray(w.transpose(0, 2, 1)).view(np.uint32).reshape(-1)
    return (reorder_weights(words, 24, w.shape[1] // 4),
            np.concatenate([np.asarray(layer[k], np.int32) for k in ("M", "k", "C")]))


def reorder_weights(words: np.ndarray, out_ch: int, in_words: int) -> np.ndarray:
    """[o][tap][word] -> [tap][word][o] (`reorderWeights` of filter.js)."""
    return np.ascontiguousarray(words.reshape(out_ch, 9, in_words).transpose(1, 2, 0)).reshape(-1)


def pick_adapter(kind: str = "discrete", backend: str | None = None):
    """'discrete' (the RTX) or 'integrated' (the Intel GPU); Vulkan unless `backend` says."""
    want = {"discrete": "DiscreteGPU", "integrated": "IntegratedGPU"}[kind]
    adapters = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info["adapter_type"] == want]
    order = [backend] if backend else ["Vulkan", "D3D12"]
    for b in order:
        for a in adapters:
            if a.info["backend_type"] == b:
                return a
    raise RuntimeError(f"no {kind} GPU adapter")


class GpuFilter:
    """The player's integer filter on one GPU, for tight I420 frames of one size."""

    def __init__(self, model_dir: Path, width: int, height: int, adapter=None,
                 slots: int = LEVEL_SLOTS, corrections: bool = False) -> None:
        """`corrections`: also what `scores_with` and `start_sums` need (the sender's side of
        docs/PLAN_more_savings.md, step 2): each level's features are kept, and the last layer can
        run again with two other sets of weights (`load_tail`)."""
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "filter.json").read_text(encoding="utf-8"))
        cfg = self.meta["config"]
        if cfg.get("temporal") or cfg.get("up"):
            raise ValueError("spatial filters only")
        blob = (model_dir / "filter.bin").read_bytes()
        self.adapter = adapter or pick_adapter("discrete")
        self.device = d = self.adapter.request_device_sync()
        self.info = dict(self.adapter.info)
        S, U, CD, CS = (wgpu.BufferUsage.STORAGE, wgpu.BufferUsage.UNIFORM, wgpu.BufferUsage.COPY_DST,
                        wgpu.BufferUsage.COPY_SRC)

        def buf(data: np.ndarray, usage) -> wgpu.GPUBuffer:
            data = np.ascontiguousarray(data)
            b = d.create_buffer(size=max(16, data.nbytes), usage=usage | CD)
            d.queue.write_buffer(b, 0, data)
            return b

        def pipe(code: str):
            return d.create_compute_pipeline(layout="auto", compute={
                "module": d.create_shader_module(code=code), "entry_point": "main"})

        self.layers = []
        for L in self.meta["layers"]:
            words = np.frombuffer(blob, np.uint32, L["w_words"], L["w_offset"])
            qp = np.frombuffer(blob, np.int32, L["q_words"], L["q_offset"])
            self.layers.append({**L, "wts": buf(reorder_weights(words, L["out_ch"], L["in_words"]), S),
                                "qp": buf(qp, S),
                                "pipeline": pipe(conv_shader(L["in_words"], L["out_ch"], L["mode"]))})
        self.pack, self.compose, self.sse = pipe(pack_shader(6)), pipe(COMPOSE_SHADER), pipe(SSE_SHADER)
        self.tail, self.features = tail_tables(self.meta, blob), 4 * self.meta["layers"][-1]["in_words"]

        # setFrame: tight I420 of width x height
        w, h = width, height
        if (w // 2) * (h // 2) % 4 or w * h % 4:
            raise ValueError("frame planes must be whole 32-bit words")
        self.w, self.h = w, h
        self.lw, self.lh = (w + 3) // 4, (h + 3) // 4
        lw, lh = self.lw, self.lh
        self.out_bytes = w * h * 3 // 2
        self.pix = d.create_buffer(size=self.out_bytes, usage=S | CD)
        self.src = d.create_buffer(size=self.out_bytes, usage=S | CD)
        words = lw * lh * 12
        self.x = d.create_buffer(size=lw * lh * 6 * 4, usage=S)
        self.a, self.b, self.h0, self.h1 = (d.create_buffer(size=words * 4, usage=S) for _ in range(4))
        self.corr = d.create_buffer(size=lw * lh * 24 * 4, usage=S)
        self.slots = slots
        self.outs = [d.create_buffer(size=self.out_bytes, usage=S | CS) for _ in range(slots)]
        frame = np.array([w, h, lw, lh, 0, w, w // 2, w * h, w * h + (w // 2) * (h // 2), w, h, 0], np.uint32)
        self.frame_u = buf(frame, U)
        # one set of per-layer dims (and so of bind groups) per level slot
        self.dims = [[buf(np.array([lw, lh, 0, L["levels"]], np.uint32), U) for L in self.layers]
                     for _ in range(slots)]

        def bg(p, entries):
            return d.create_bind_group(layout=p.get_bind_group_layout(0), entries=[
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                for i, b in enumerate(entries)])

        feats = [d.create_buffer(size=words * 4, usage=S) for _ in range(slots)] if corrections else [self.a] * slots
        self.pack_bg = bg(self.pack, [self.pix, self.x, self.frame_u])
        self.layer_bgs = []
        for s in range(slots):
            cur, hcur, groups = self.x, self.h0, []
            for i, L in enumerate(self.layers):
                dst = self.corr if L["mode"] == "tail" else self.b if L["mode"] == "relu" else self.a
                if i == len(self.layers) - 2:
                    dst = feats[s]
                if L["mode"] == "head":
                    entries = [cur, L["wts"], L["qp"], dst, self.dims[s][i], hcur]
                elif L["mode"] == "relu":
                    entries = [hcur, L["wts"], L["qp"], dst, self.dims[s][i]]
                elif L["mode"] == "add":
                    nxt = self.h1 if hcur is self.h0 else self.h0
                    entries = [cur, L["wts"], L["qp"], dst, self.dims[s][i], nxt, hcur]
                    hcur = nxt
                else:
                    entries = [cur, L["wts"], L["qp"], dst, self.dims[s][i]]
                groups.append(bg(L["pipeline"], entries))
                cur = dst
            self.layer_bgs.append(groups)
        self.compose_bgs = [bg(self.compose, [self.pix, self.corr, self.outs[s], self.frame_u])
                            for s in range(slots)]
        total = self.out_bytes // 4
        self.sse_groups = (total + 255) // 256
        self.region = (self.sse_groups * 12 + 255) // 256 * 256   # storage offsets: multiples of 256
        regions = 3 * slots + 1 if corrections else slots + 1
        self.parts = d.create_buffer(size=regions * self.region, usage=S | CS)
        self.sse_u = buf(np.array([w * h // 4, (w // 2) * (h // 2) // 4, total, 0], np.uint32), U)
        self.sse_bgs = []
        if corrections:
            self.out_c = d.create_buffer(size=self.out_bytes, usage=S | CS)
        for s in range(regions):       # the slots' outputs, "off" (the decoded frame), the corrected ones
            part = {"buffer": self.parts, "offset": s * self.region, "size": self.sse_groups * 12}
            entries = [{"binding": 0, "resource": {"buffer": self.outs[s] if s < slots else self.pix if s == slots
                                                   else self.out_c,
                                                   "offset": 0, "size": self.out_bytes}},
                       {"binding": 1, "resource": {"buffer": self.src, "offset": 0, "size": self.out_bytes}},
                       {"binding": 2, "resource": part},
                       {"binding": 3, "resource": {"buffer": self.sse_u, "offset": 0, "size": 16}}]
            self.sse_bgs.append(d.create_bind_group(layout=self.sse.get_bind_group_layout(0), entries=entries))
        self.pending = False
        if not corrections:
            return
        T, F = self.layers[-1], self.features
        self.tails = [[buf(x, S) for x in tail_buffers(self.tail)] for _ in range(2)]
        self.tail_bgs = [[bg(T["pipeline"], [feats[s], *self.tails[k], self.corr, self.dims[s][-1]])
                          for s in range(slots)] for k in range(2)]
        self.compose_c = bg(self.compose, [self.pix, self.corr, self.out_c, self.frame_u])
        self.x_src = d.create_buffer(size=lw * lh * 6 * 4, usage=S)
        self.pack_src = bg(self.pack, [self.src, self.x_src, self.frame_u])
        self.sums = d.create_buffer(size=8 * (F * (F + 1) // 2 + 25 * F + 48), usage=S | CS | CD)
        self.sum = pipe(sums_shader(F))
        self.sum_bgs = [bg(self.sum, [feats[s], self.x, self.x_src, self.corr, self.sums, self.dims[s][-1]])
                        for s in range(slots)]

    def _encode(self, levels: list[int], score: bool, tails: tuple[int, ...] = ()):
        d = self.device
        for s, lv in enumerate(levels):
            for i, L in enumerate(self.layers):
                if L["levels"] > 1:
                    d.queue.write_buffer(self.dims[s][i], 8, np.array([lv], np.uint32))
        enc = d.create_command_encoder()
        p = enc.begin_compute_pass()
        p.set_pipeline(self.pack)
        p.set_bind_group(0, self.pack_bg)
        p.dispatch_workgroups((self.lw + 7) // 8, (self.lh + 7) // 8)
        for s in range(len(levels)):
            for L, g in zip(self.layers, self.layer_bgs[s]):
                p.set_pipeline(L["pipeline"])
                p.set_bind_group(0, g)
                p.dispatch_workgroups((self.lw + TW - 1) // TW, (self.lh + TH - 1) // TH)
            p.set_pipeline(self.compose)
            p.set_bind_group(0, self.compose_bgs[s])
            p.dispatch_workgroups((self.out_bytes // 4 + 63) // 64)
            for k in tails:                         # the last layer again, with other weights
                p.set_pipeline(self.layers[-1]["pipeline"])
                p.set_bind_group(0, self.tail_bgs[k][s])
                p.dispatch_workgroups((self.lw + TW - 1) // TW, (self.lh + TH - 1) // TH)
                p.set_pipeline(self.compose)
                p.set_bind_group(0, self.compose_c)
                p.dispatch_workgroups((self.out_bytes // 4 + 63) // 64)
                p.set_pipeline(self.sse)
                p.set_bind_group(0, self.sse_bgs[self.slots * (k + 1) + 1 + s])
                p.dispatch_workgroups(self.sse_groups)
        if score:
            p.set_pipeline(self.sse)
            for s in list(range(len(levels))) + [self.slots]:
                p.set_bind_group(0, self.sse_bgs[s])
                p.dispatch_workgroups(self.sse_groups)
        p.end()
        d.queue.submit([enc.finish()])

    def filter(self, dec: np.ndarray, levels: list[int]) -> list[np.ndarray]:
        """Filtered tight I420 frames (flat uint8) of `dec` at `levels`."""
        if not 1 <= len(levels) <= self.slots:
            raise ValueError("1..slots levels")
        self.device.queue.write_buffer(self.pix, 0, np.ascontiguousarray(dec))
        self._encode(levels, score=False)
        return [np.frombuffer(self.device.queue.read_buffer(self.outs[s]), np.uint8).copy()
                for s in range(len(levels))]

    def scores(self, src: np.ndarray, dec: np.ndarray, levels: list[int]) -> np.ndarray:
        """Per-plane squared error [len(levels) + 1, 3] (int64) of each level's output and of
        the decoded frame ("off", last) against the source; all tight I420 (flat uint8)."""
        if not 1 <= len(levels) <= self.slots:
            raise ValueError("1..slots levels")
        q = self.device.queue
        q.write_buffer(self.pix, 0, np.ascontiguousarray(dec))
        q.write_buffer(self.src, 0, np.ascontiguousarray(src))
        self._encode(levels, score=True)
        return self._errors(list(range(len(levels))) + [self.slots])

    def _errors(self, rows: list[int]) -> np.ndarray:
        raw = np.frombuffer(self.device.queue.read_buffer(self.parts), np.uint32)
        n = self.sse_groups * 3
        return np.stack([raw[r * self.region // 4:r * self.region // 4 + n].reshape(-1, 3).astype(np.int64).sum(0)
                         for r in rows])

    def load_tail(self, k: int, layer: dict[str, np.ndarray]) -> None:
        """Other weights for the last layer (`correction.fold`), as number `k` (0 or 1)."""
        for b, x in zip(self.tails[k], tail_buffers(layer)):
            self.device.queue.write_buffer(b, 0, np.ascontiguousarray(x))

    def scores_with(self, src: np.ndarray, dec: np.ndarray, levels: list[int], tails: tuple[int, ...]
                    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """`scores`, and for each loaded last layer in `tails` the squared errors [levels, 3] with it."""
        if not 1 <= len(levels) <= self.slots:
            raise ValueError("1..slots levels")
        q, n = self.device.queue, len(levels)
        q.write_buffer(self.pix, 0, np.ascontiguousarray(dec))
        q.write_buffer(self.src, 0, np.ascontiguousarray(src))
        self._encode(levels, score=True, tails=tails)
        got = self._errors([*range(n), self.slots, *(self.slots * (k + 1) + 1 + s for k in tails for s in range(n))])
        return got[:n + 1], [got[n + 1 + t * n:n + 1 + (t + 1) * n] for t in range(len(tails))]

    def start_sums(self, slot: int) -> None:
        """Starts the sums for the frame just scored, at the level in `slot`; `finish_sums` fetches them."""
        d = self.device
        enc = d.create_command_encoder()
        enc.clear_buffer(self.sums)
        p = enc.begin_compute_pass()
        p.set_pipeline(self.pack)
        p.set_bind_group(0, self.pack_src)
        p.dispatch_workgroups((self.lw + 7) // 8, (self.lh + 7) // 8)
        p.set_pipeline(self.layers[-1]["pipeline"])
        p.set_bind_group(0, self.layer_bgs[slot][-1])
        p.dispatch_workgroups((self.lw + TW - 1) // TW, (self.lh + TH - 1) // TH)
        p.set_pipeline(self.sum)
        p.set_bind_group(0, self.sum_bgs[slot])
        p.dispatch_workgroups((self.lw * self.lh + 63) // 64)
        p.end()
        d.queue.submit([enc.finish()])
        self.pending = True

    def finish_sums(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
        if not self.pending:
            return None
        self.pending = False
        raw = np.frombuffer(self.device.queue.read_buffer(self.sums), np.uint32)
        return read_sums(raw, self.features, self.lw * self.lh)


def psnr_from_sse(sse: np.ndarray, width: int, height: int, cap: float = 100.0) -> np.ndarray:
    """6:1:1 plane PSNR from squared errors [k, 3], capped like `filter._plane_psnr`."""
    n = np.array([width * height, width * height / 4, width * height / 4])
    with np.errstate(divide="ignore"):
        p = 10 * np.log10(255.0 ** 2 * n / sse)
    return np.minimum(np.nan_to_num(p, posinf=cap), cap)
