"""The normal picture when the filter cannot run (web/hybrid/plain.js) under Node with a pretended
WebGPU, and the verdict of scripts/hybrid_plain_check.py."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
NODE = shutil.which("node")

FAKE = """
import { Gpu, PlainScreen, pictureError, toPixels } from './plain.mjs';
const FEATURE = 'packed_4x8_integer_dot_product';
// a pretended WebGPU: what it offers, and errors its error scopes report
function world({ gpu = true, features = [FEATURE], adapter = {}, request = null, scope = null, never = false } = {}) {
  const w = { listeners: {}, lose: null, scopes: 0 };
  w.device = { lost: new Promise((r) => { w.lose = r; }), addEventListener: (k, f) => { w.listeners[k] = f; },
    pushErrorScope: () => { w.scopes++; }, popErrorScope: async () => { w.scopes--; return w.scopes === 0 ? scope : null; },
    queue: { onSubmittedWorkDone: () => (never ? new Promise(() => {}) : Promise.resolve()) } };
  const a = adapter && { info: { vendor: 'v', architecture: 'a' }, requestDevice: request || (async () => w.device) };
  const value = { gpu: gpu ? { wgslLanguageFeatures: features && new Set(features), requestAdapter: async () => { if (adapter === 'throws') throw new Error('x'); return a; } } : undefined };
  Object.defineProperty(globalThis, 'navigator', { value, configurable: true });
  return w;
}
const out = {};
const say = (g) => ({ ok: g.ok, why: g.why, info: g.info });
"""


def run_js(tmp: Path, body: str) -> dict:
    (tmp / "plain.mjs").write_text((ROOT / "web/hybrid/plain.js").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp / "t.mjs").write_text(FAKE + body + "\nprocess.stdout.write(JSON.stringify(out));", encoding="utf-8")
    r = subprocess.run([NODE, str(tmp / "t.mjs")], capture_output=True, text=True, cwd=tmp, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_every_way_webgpu_can_be_missing(tmp_path):
    got = run_js(tmp_path, """
world({ gpu: false }); out.none = say(await Gpu.open());
world({ features: null }); out.old1 = say(await Gpu.open());
world({ features: [] }); out.old2 = say(await Gpu.open());
world({ adapter: null }); out.adapter = say(await Gpu.open());
world({ adapter: 'throws' }); out.adapterThrows = say(await Gpu.open());
world({ request: async () => { throw new Error('no'); } }); out.device = say(await Gpu.open());
world(); out.works = say(await Gpu.open());
for (const fail of ['webgpu', 'adapter', 'device']) { world(); out['test_' + fail] = say(await Gpu.open({ fail })); }
""")
    assert got["works"] == {"ok": True, "why": None, "info": {"vendor": "v", "architecture": "a"}}
    for k, v in got.items():
        if k != "works":
            assert v["ok"] is False and v["why"], k
    assert got["none"]["why"] == got["test_webgpu"]["why"] == "this browser has no WebGPU"
    assert got["adapter"]["why"] == got["test_adapter"]["why"] == got["adapterThrows"]["why"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_it_stops_for_good_and_leaves_nobody_waiting(tmp_path):
    got = run_js(tmp_path, """
{ const w = world(); const g = await Gpu.open(); await g.tryStart(async () => {}); out.fine = [say(g), w.scopes]; }
{ world({ scope: new Error('bad shader') }); const g = await Gpu.open(); await g.tryStart(async () => {}); out.scope = say(g); }
{ const w = world(); const g = await Gpu.open(); await g.tryStart(async () => { throw new Error('no model'); }); out.start = [say(g), w.scopes]; }
{ const w = world({ never: true }); const g = await Gpu.open(); const told = []; g.onStop = (x) => told.push(x);
  const waits = [g.finished()]; out.one = g.behind(); waits.push(g.finished()); out.two = g.behind(); const before = g.pending.size;
  w.lose({ reason: 'unknown' }); await Promise.all(waits); await g.finished();
  w.listeners.uncapturederror({ error: { message: 'later' } });
  out.lost = { ...say(g), told, before, after: g.pending.size }; }
{ const w = world(); const g = await Gpu.open(); for (let i = 0; i < 1000; i++) await g.finished(); out.left = g.pending.size;
  w.listeners.uncapturederror({ error: { message: 'out of memory' } }); out.error = say(g); }
""")
    assert got["fine"][0]["ok"] and got["fine"][1] == 0
    assert got["scope"]["why"] == "the filter did not start: bad shader"
    assert got["start"][0]["why"] == "the filter did not start: no model" and got["start"][1] == 0
    lost = got["lost"]
    assert lost["why"] == "the graphics driver stopped (unknown)" and lost["told"] == [lost["why"]]
    assert got["one"] is False and got["two"] is True                   # two frames in work: behind
    assert lost["before"] == 2 and lost["after"] == 0 and got["left"] == 0
    assert got["error"]["why"] == "a graphics error: out of memory"


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_colour_check_tells_the_two_matrices_apart(tmp_path):
    got = run_js(tmp_path, """
const w = 64, h = 64;
function make(nv12, kr, kb) {            // a colourful decoded frame, and it converted by one matrix
  const stride = w + 16, cs = nv12 ? stride : stride / 2;
  const layout = { nv12, ystride: stride, cstride: cs, coff: stride * h, voff: stride * h + cs * h / 2 };
  const buf = new Uint8Array(stride * h * 2), rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const U = 90 + (x >> 4) * 20, V = 170 - (y >> 4) * 20, Y = 90 + (x + y) % 40, cx = x >> 1, cy = y >> 1;
    buf[y * stride + x] = Y;
    if (nv12) { buf[layout.coff + cy * cs + 2 * cx] = U; buf[layout.coff + cy * cs + 2 * cx + 1] = V; }
    else { buf[layout.coff + cy * cs + cx] = U; buf[layout.voff + cy * cs + cx] = V; }
    const a = (Y - 16) / 219, u = (U - 128) / 224, v = (V - 128) / 224, kg = 1 - kr - kb;
    rgba.set([255 * (a + 2 * (1 - kr) * v), 255 * (a - (2 * kb * (1 - kb) * u + 2 * kr * (1 - kr) * v) / kg), 255 * (a + 2 * (1 - kb) * u), 255], 4 * (y * w + x));
  }
  return pictureError(rgba, buf, layout, w, h);
}
out.right = [make(false, 0.2126, 0.0722), make(true, 0.2126, 0.0722)];
out.wrong = make(false, 0.299, 0.114);
const black = new Uint8ClampedArray(w * h * 4), b = new Uint8Array(w * h * 2).fill(128);
out.black = pictureError(black, b, { nv12: false, ystride: w, cstride: w / 2, coff: w * h, voff: w * h * 5 / 4 }, w, h);
""")
    for e in got["right"]:
        assert e["bt709"] < 0.5 and e["bt601"] > 3
    assert got["wrong"]["bt709"] > 3 and got["wrong"]["bt601"] < 0.5
    assert got["black"]["bt709"] > 100


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_our_own_conversion_equals_the_formula(tmp_path):
    got = run_js(tmp_path, """
const cl = (x) => Math.min(255, Math.max(0, 255 * x));
let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) >> 16 & 255;
out.worst = 0; out.alpha = true;
for (const [w, h] of [[64, 48], [33, 17]]) for (const nv12 of [false, true]) {
  const ch = (h + 1) >> 1, ys = w + 7, cs = nv12 ? 2 * ((w + 1) >> 1) + 6 : ((w + 1) >> 1) + 5;
  const layout = { nv12, ystride: ys, cstride: cs, coff: ys * h + 11, voff: ys * h + 11 + cs * ch };
  const buf = new Uint8Array(layout.voff + cs * ch).map(rnd), px = new Uint32Array(w * h);
  toPixels(buf, layout, w, h, px);
  const rgba = new Uint8Array(px.buffer);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const c = (y >> 1) * cs, cx = x >> 1;
    const Y = (buf[y * ys + x] - 16) / 219;
    const U = (buf[layout.coff + c + (nv12 ? 2 * cx : cx)] - 128) / 224, V = (buf[nv12 ? layout.coff + c + 2 * cx + 1 : layout.voff + c + cx] - 128) / 224;
    const want = [cl(Y + 1.5748 * V), cl(Y - 0.1873 * U - 0.4681 * V), cl(Y + 1.8556 * U)];
    want.forEach((q, k) => { out.worst = Math.max(out.worst, Math.abs(q - rgba[4 * (y * w + x) + k])); });
    if (rgba[4 * (y * w + x) + 3] !== 255) out.alpha = false;
  }
}
const w = 1920, h = 1080, big = new Uint8Array(w * h * 3 / 2).map(rnd), px = new Uint32Array(w * h);
const l = { nv12: false, ystride: w, cstride: w / 2, coff: w * h, voff: w * h * 5 / 4 };
for (let i = 0; i < 5; i++) toPixels(big, l, w, h, px);
const t = performance.now(); for (let i = 0; i < 10; i++) toPixels(big, l, w, h, px); out.ms = (performance.now() - t) / 10;
""")
    assert got["worst"] <= 0.51 and got["alpha"]
    print("1080p frame:", got["ms"], "ms")


def test_the_verdict_for_a_working_filter():
    import hybrid_plain_check as pc

    def run(change=lambda x: x, **top):
        rows = [change({"n": i, "level": 3, "shown": "filter", "screen": "gpu", "after_sound_ms": 1.0,
                        "due": 1000 + i * 100 / 3, "drawn": 1001 + i * 100 / 3}) for i in range(480)]
        return pc.judge_working({"mode": "live", "frames": rows, "no_filter": None, "counts": {"late": 0, "busy": 0}, **top})
    plain = {"shown": "plain", "screen": "plain"}
    assert run()["passed"]
    assert run(lambda x: {**x, **plain} if x["n"] < 100 else x)["passed"]                     # a slow start
    assert not run(lambda x: {**x, **plain} if x["n"] % 50 == 0 else x)["passed"]             # 2% later on
    assert run(lambda x: {**x, **plain, "level": 15} if x["n"] % 50 == 0 else x)["passed"]    # the sender's "off"
    assert not run(lambda x: {**x, "drawn": x["due"] + 40} if x["n"] < 5 else x)["passed"]
    assert not run(lambda x: {**x, "screen": None} if x["n"] == 7 else x)["passed"]
    assert not run(no_filter="lost")["passed"] and not run(lambda x: {**x, "level": 15})["passed"]
    assert not run(lambda x: {**x, "after_sound_ms": 9.0} if x["n"] < 30 else x)["passed"]


def test_the_plain_verdict():
    import hybrid_plain_check as pc

    def live(n=450, **change):
        rows = [{"n": i, "pts": 3000 * i, "screen": "plain", "after_sound_ms": 0.5, "due": 1000 + i * 100 / 3, "drawn": 1001 + i * 100 / 3,
                 **({"picture_error": {"bt709": 0.6, "bt601": 4.0}} if i % 30 == 0 else {})} for i in range(n)]
        r = {"mode": "live", "frames": rows, "no_filter": "this browser has no WebGPU", "counts": {"late": 0},
             "sound": {"counts": {"played": 700, "late": 0, "missing": 0}}}
        return {**r, **change}
    assert pc.judge(live())["passed"]
    assert not pc.judge({"error": "x"})["passed"]
    assert not pc.judge(live(no_filter=None))["checks"]["says_why"]
    assert not pc.judge(live(counts={"late": 5}))["checks"]["all_drawn"]
    assert not pc.judge(live(sound={"counts": {"played": 700, "late": 1, "missing": 0}}))["checks"]["sound_together"]

    def edit(f, **change):
        r = live(**change)
        r["frames"] = [y for y in (f(dict(x)) for x in r["frames"]) if y]
        return pc.judge(r)["checks"]
    assert not edit(lambda x: None if x["n"] == 100 else x)["all_drawn"]                       # a hole
    assert not edit(lambda x: {**x, "screen": None} if x["n"] == 100 else x)["all_drawn"]      # never drawn
    assert not edit(lambda x: {**x, "screen": "gpu"} if x["n"] == 100 else x)["all_drawn"]
    assert not edit(lambda x: {**x, "picture_error": {"bt709": 1.6, "bt601": 4.0}} if x["n"] == 90 else x)["right_picture"]
    assert not edit(lambda x: {k: v for k, v in x.items() if k != "picture_error"})["right_picture"]
    assert not edit(lambda x: {**x, "picture_error": {"bt709": 0.6, "bt601": 0.7}})["right_picture"]     # a blind control
    assert not edit(lambda x: {**x, "after_sound_ms": 9.0} if x["n"] < 30 else x)["sound_together"]
    def slow(k):
        return lambda x: {**x, "drawn": x["due"] + 40} if x["n"] < k else x
    assert edit(slow(4))["all_drawn"] and not edit(slow(5))["all_drawn"]                       # 1% of 450
    # the device lost at frame 150 (due 6000)
    lost = {"no_filter": "the graphics driver stopped (unknown)", "test_lost_at": 6000.0}

    def gpu_first(x, until=150):
        return {**x, "screen": "gpu", "picture_error": None} if x["n"] < until else x
    assert all(edit(gpu_first, **lost).values())
    assert not edit(gpu_first, **{**lost, "test_lost_at": None})["all_drawn"]                  # nobody knows when
    assert all(edit(lambda x: None if 150 <= x["n"] < 164 else gpu_first(x), **lost).values())
    assert not edit(lambda x: None if 150 <= x["n"] < 166 else gpu_first(x), **lost)["all_drawn"]
    assert all(edit(lambda x: gpu_first(x, 164), **lost).values())                             # drawn on a dead device
    assert not edit(lambda x: gpu_first(x, 166), **lost)["all_drawn"]
    assert not edit(lambda x: {**gpu_first(x), "drawn": x["due"] + (50 if 150 <= x["n"] < 166 else 1)}, **lost)["all_drawn"]
