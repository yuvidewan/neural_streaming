"""The player's side-message code (web/hybrid/sei.js) under Node: it must agree with the sender's
(src/nvc/hybrid/sei.py) and never throw on malformed input (R20)."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from nvc.hybrid import sei

NODE = shutil.which("node")
FFMPEG = shutil.which("ffmpeg")
WEB = Path(__file__).resolve().parents[1] / "web" / "hybrid"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run_js(tmp_path: Path, body: str, data: dict) -> dict:
    for name in ("sei.js", "filter.js"):
        (tmp_path / name.replace(".js", ".mjs")).write_text((WEB / name).read_text(encoding="utf-8"),
                                                          encoding="utf-8")
    shutil.copy(WEB / "correction.js", tmp_path)
    (tmp_path / "data.json").write_text(json.dumps(data), encoding="utf-8")
    script = tmp_path / "t.mjs"
    script.write_text("import * as sei from './sei.mjs';\nimport { accessUnits } from './filter.mjs';\n"
                      "import * as co from './correction.js';\n"
                      "import { readFileSync } from 'fs';\n"
                      "const data = JSON.parse(readFileSync('data.json', 'utf8'));\n"
                      "const hex = (s) => Uint8Array.from(Buffer.from(s, 'hex'));\n"
                      + body + "\n", encoding="utf-8")
    out = subprocess.run([NODE, str(script)], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def foreign_sei(rng: random.Random) -> bytes:
    """An SEI NAL with some other message first (another type, or our type with another UUID),
    then possibly ours."""
    other = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 300)))
    kind = rng.randrange(3)
    if kind == 0:
        msg = bytes([4]) + bytes([255] * (len(other) // 255)) + bytes([len(other) % 255]) + other
    else:
        body = bytes(16) + other[:20] if kind == 1 else other
        msg = bytes([5]) + bytes([255] * (len(body) // 255)) + bytes([len(body) % 255]) + body
    ours = sei.sei_nal(rng.randrange(16), rng.randrange(16), rng.randrange(1 << 32))[5:-1]
    rbsp = msg + (ours if rng.random() < 0.5 else b"") + b"\x80"
    return b"\x06" + sei._escape(rbsp)


def test_parser_agrees_with_the_sender(tmp_path):
    rng = random.Random(4)
    nals = [sei.sei_nal(v, lv, c)[4:] for v, lv, c in
            [(6, 3, 0), (1, 15, 0xFFFFFFFF), (2, 0, 3), (0, 0, 0), (7, 14, 0x00000300)]]
    nals += [sei.sei_nal(rng.randrange(16), rng.randrange(16), rng.randrange(1 << 32))[4:] for _ in range(300)]
    nals += [foreign_sei(rng) for _ in range(300)]
    got = run_js(tmp_path, "process.stdout.write(JSON.stringify(data.nals.map((n) => sei.parseSei(hex(n)))));",
                 {"nals": [n.hex() for n in nals]})
    for n, g in zip(nals, got):
        want = sei.parse_sei(n)
        assert (g is None) == (want is None)
        if want is not None:
            assert (g["version"], g["level"], g["crc"]) == (want.version, want.level, want.crc)
    assert sum(g is not None for g in got) > 400


def test_crc_and_frame_crc_layouts(tmp_path):
    rng = np.random.default_rng(1)
    bufs = [rng.integers(0, 256, n, dtype=np.uint8) for n in (0, 1, 7, 1000, 65537)]
    w, h = 12, 8
    y = rng.integers(0, 256, (h, w), dtype=np.uint8)
    u = rng.integers(0, 256, (h // 2, w // 2), dtype=np.uint8)
    v = rng.integers(0, 256, (h // 2, w // 2), dtype=np.uint8)
    ys, cs = 16, 8                                      # padded strides, as decoders produce
    i420 = np.zeros(ys * h + 2 * cs * (h // 2), np.uint8)
    for r in range(h):
        i420[r * ys:r * ys + w] = y[r]
    coff, voff = ys * h, ys * h + cs * (h // 2)
    for r in range(h // 2):
        i420[coff + r * cs:coff + r * cs + w // 2] = u[r]
        i420[voff + r * cs:voff + r * cs + w // 2] = v[r]
    nv12 = np.zeros(ys * h + ys * (h // 2), np.uint8)
    for r in range(h):
        nv12[r * ys:r * ys + w] = y[r]
    for r in range(h // 2):
        nv12[coff + r * ys:coff + r * ys + w:2] = u[r]
        nv12[coff + r * ys + 1:coff + r * ys + w:2] = v[r]
    got = run_js(tmp_path, """
const crcs = data.bufs.map((b) => sei.crc32Update(0, hex(b)));
const i420 = sei.frameCrc(hex(data.i420), { nv12: false, ystride: 16, cstride: 8, coff: data.coff, voff: data.voff }, 12, 8);
const nv12 = sei.frameCrc(hex(data.nv12), { nv12: true, ystride: 16, cstride: 16, coff: data.coff, voff: 0 }, 12, 8);
process.stdout.write(JSON.stringify({ crcs, i420, nv12 }));""",
                 {"bufs": [b.tobytes().hex() for b in bufs], "i420": i420.tobytes().hex(),
                  "nv12": nv12.tobytes().hex(), "coff": coff, "voff": voff})
    assert got["crcs"] == [zlib.crc32(b.tobytes()) for b in bufs]
    assert got["i420"] == got["nv12"] == sei.frame_crc(y, u, v)


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
def test_levels_tracked_on_a_real_stream(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (48 * 3 // 2, 64), dtype=np.uint8)
    raw = b"".join(np.roll(base, i, 1).tobytes() for i in range(40))
    stream = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
                             "yuv420p", "-s", "64x48", "-r", "30", "-i", "-", "-c:v", "libx264", "-bf", "0",
                             "-g", "10", "-f", "h264", "-"], input=raw, capture_output=True, check=True).stdout
    sp = sei.AccessUnitSplitter()
    aus = sp.feed(stream) + sp.flush()
    sched, out, want, last = sei.SideSchedule(), [], [], None
    for i, au in enumerate(aus):
        level = [3, 3, 3, 7, 7, 15, 15, 2][i % 8]
        if sched.due(sei.is_idr(au), level):
            au = sei.insert(au, sei.sei_nal(6, level, 1234 + i))
            last = level
        out.append(au)
        want.append(last)
    got = run_js(tmp_path, """
const units = accessUnits(hex(data.stream));
const t = new sei.LevelTracker();
process.stdout.write(JSON.stringify(units.map((u) => { const s = t.next(sei.readSide(u.data), u.key); return s ? s.level : null; })));""",
                 {"stream": b"".join(out).hex()})
    assert got == want and len(got) == 40


def test_fuzz_never_throws(tmp_path):
    good = [sei.sei_nal(6, 9, 0x12345678)[4:].hex(), foreign_sei(random.Random(2)).hex()]   # NALs, no start code
    got = run_js(tmp_path, """
let s = 7;
const rnd = (n) => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return (s >>> 8) % n; };
const seeds = data.good.map(hex);
let found = 0, runs = 0;
for (let it = 0; it < 200000; it++) {
  let b;
  const k = rnd(4);
  if (k === 0) { b = new Uint8Array(rnd(64)); for (let i = 0; i < b.length; i++) b[i] = rnd(256); }
  else if (k === 1) { const g = seeds[rnd(seeds.length)]; b = g.slice(0, rnd(g.length + 1)); }
  else if (k === 2) { b = seeds[rnd(seeds.length)].slice(); for (let m = 0; m < 1 + rnd(3); m++) b[rnd(b.length)] = rnd(256); }
  else { b = new Uint8Array(4 + rnd(80)); for (let i = 0; i < b.length; i++) b[i] = [0, 0, 1, 6, 5, 255, rnd(256)][rnd(7)]; }
  if (sei.parseSei(b)) found++;
  sei.readSide(b); sei.nalUnits(b); accessUnits(b);
  if (co) { try { co.decode(b, 48); } catch (e) { if (!e.message.startsWith("damaged correction")) throw e; } }
  runs++;
}
process.stdout.write(JSON.stringify({ runs, found }));""", {"good": good})
    assert got["runs"] == 200000 and got["found"] > 1000     # the mutations reach valid messages too


def test_damaged_messages_read_the_same():
    """20,000 access units with damaged messages (200,000 in `hybrid_broken.py messages`): both readers
    say the same, and the trackers give the same."""
    import sys
    sys.path.insert(0, str(WEB.parents[1] / "scripts"))
    import hybrid_broken as hb
    got = hb.messages(20000, 1)
    assert got["units"] == 20000 and got["differ"] == 0 and got["exceptions"] == 0
    assert got["damaged"] > 5000 and got["with_correction"] > 1000


def test_corrections_are_read_and_applied_as_in_python(tmp_path):
    from nvc.hybrid import correction as co
    rng = np.random.default_rng(6)
    cases, want = [], []
    for name, folder in (("s3_c", "model_s3_c"), ("pilot_fix", "model_pilot_fix"), ("full_fix", "model_full_fix"), ("light_fix", "model_light_fix"),
                         ("light", "model_light")):
        units = np.array(json.loads((WEB.parents[1] / "configs" / f"hybrid_correction_{name}.json").read_text())["units"])
        meta = json.loads((WEB / folder / "filter.json").read_text())
        blob = (WEB / folder / "filter.bin").read_bytes()
        tail, n = co.tail_tables(meta, blob), len(units)
        for t in range(60):
            q = np.zeros((n, 24), np.int64)
            size = [1, 3, 12, 60, 127][t % 5]
            some = rng.random((n, 24)) < [0.0, 0.02, 0.2, 0.8][t % 4]
            q[some] = rng.integers(-size, size + 1, int(some.sum()))
            step = int(rng.integers(0, 12))
            data = co.encode(q, step)
            if t % 3 == 2:                                     # damaged: some correction, the same one in both
                b = bytearray(data)
                b[int(rng.integers(1, len(b)))if len(b) > 1 else 0] ^= 1 << int(rng.integers(0, 8))
                data = bytes(b)
            try:
                q, step = co.decode(data, n - 1)
                got = co.fold(tail, q, step, units)
                w = np.asarray(got["w"], np.int8).reshape(24, -1, 9).transpose(0, 2, 1)
                out = {"q": q.ravel().tolist(), "step": step, "w": np.ascontiguousarray(w).tobytes().hex(),
                       "qp": np.concatenate([got["M"], got["k"], got["C"]]).tolist()}
            except ValueError:
                out = None
            cases.append({"folder": folder, "data": data.hex(), "units": units.tolist()})
            want.append(out)
    got = run_js(tmp_path, """
const out = [], files = new Map();
for (const c of data.cases) {
  if (!files.has(c.folder)) {
    const read = (n) => readFileSync(`${data.web}/${c.folder}/${n}`), bin = read("filter.bin"), L = JSON.parse(read("filter.json")).layers.at(-1);
    const b = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length);
    files.set(c.folder, [new Int8Array(b, L.w_offset, 4 * L.w_words), new Int32Array(b, L.q_offset, L.q_words)]);
  }
  const [w, qp] = files.get(c.folder);
  try {
    const d = co.decode(hex(c.data), c.units.length - 1), r = co.fold(w, qp, d, c.units);
    out.push({ q: Array.from(d.q), step: d.step, w: Buffer.from(r.w.buffer).toString("hex"), qp: Array.from(r.qp) });
  } catch (e) { out.push(null); }
}
process.stdout.write(JSON.stringify(out));""", {"cases": cases, "web": WEB.as_posix()})
    assert sum(w is None for w in want) < 60 and sum(w is not None for w in want) > 120
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, k
