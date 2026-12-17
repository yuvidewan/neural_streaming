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
                 slots: int = LEVEL_SLOTS) -> None:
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

        self.pack_bg = bg(self.pack, [self.pix, self.x, self.frame_u])
        self.layer_bgs = []
        for s in range(slots):
            cur, hcur, groups = self.x, self.h0, []
            for i, L in enumerate(self.layers):
                dst = self.corr if L["mode"] == "tail" else self.b if L["mode"] == "relu" else self.a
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
        self.parts = d.create_buffer(size=(slots + 1) * self.region, usage=S | CS)
        self.sse_u = buf(np.array([w * h // 4, (w // 2) * (h // 2) // 4, total, 0], np.uint32), U)
        self.sse_bgs = []
        for s in range(slots + 1):                  # the slots' outputs, then "off" (the decoded frame)
            part = {"buffer": self.parts, "offset": s * self.region, "size": self.sse_groups * 12}
            entries = [{"binding": 0, "resource": {"buffer": self.outs[s] if s < slots else self.pix,
                                                   "offset": 0, "size": self.out_bytes}},
                       {"binding": 1, "resource": {"buffer": self.src, "offset": 0, "size": self.out_bytes}},
                       {"binding": 2, "resource": part},
                       {"binding": 3, "resource": {"buffer": self.sse_u, "offset": 0, "size": 16}}]
            self.sse_bgs.append(d.create_bind_group(layout=self.sse.get_bind_group_layout(0), entries=entries))

    def _encode(self, levels: list[int], score: bool):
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
        raw = np.frombuffer(q.read_buffer(self.parts), np.uint32)
        rows = list(range(len(levels))) + [self.slots]
        n = self.sse_groups * 3
        return np.stack([raw[r * self.region // 4:r * self.region // 4 + n].reshape(-1, 3).astype(np.int64).sum(0)
                         for r in rows])


def psnr_from_sse(sse: np.ndarray, width: int, height: int, cap: float = 100.0) -> np.ndarray:
    """6:1:1 plane PSNR from squared errors [k, 3], capped like `filter._plane_psnr`."""
    n = np.array([width * height, width * height / 4, width * height / 4])
    with np.errstate(divide="ignore"):
        p = 10 * np.log10(255.0 ** 2 * n / sse)
    return np.minimum(np.nan_to_num(p, posinf=cap), cap)
