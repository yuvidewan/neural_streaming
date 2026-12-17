"""The player's MPEG-TS demuxer (web/hybrid/ts.js) under Node, against ffmpeg/ffprobe (R19), and
fuzzed (R20: it must never throw)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from nvc.hybrid import sei

NODE, FFMPEG, FFPROBE = shutil.which("node"), shutil.which("ffmpeg"), shutil.which("ffprobe")
WEB = Path(__file__).resolve().parents[1] / "web" / "hybrid"
pytestmark = pytest.mark.skipif(None in (NODE, FFMPEG, FFPROBE), reason="needs node, ffmpeg, ffprobe")


def make_ts(tmp: Path) -> tuple[Path, list]:
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (48 * 3 // 2, 64), dtype=np.uint8)
    raw = b"".join(np.roll(base, i, 1).tobytes() for i in range(60))
    es = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                         "-s", "64x48", "-r", "30", "-i", "-", "-c:v", "libx264", "-bf", "0", "-g", "15",
                         "-f", "h264", "-"], input=raw, capture_output=True, check=True).stdout
    sp = sei.AccessUnitSplitter()
    aus, sides, sched = [], [], sei.SideSchedule()
    for i, au in enumerate(sp.feed(es) + sp.flush()):
        lv = [2, 2, 5, 5, 5, 15, 9][i % 7]
        if sched.due(sei.is_idr(au), lv):
            au = sei.insert(au, sei.sei_nal(6, lv, 777 + i))
        aus.append(au)
        sides.append(sei.read_side(au))
    (tmp / "v.264").write_bytes(b"".join(aus))
    ts = tmp / "t.ts"
    # raw H.264 carries no timestamps: ffmpeg generates them (+genpts at 30 frames/s); the audio
    # (1 kHz beeps, 50 ms every second) is given the video's length (-shortest would cut it to 0)
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-fflags", "+genpts", "-r", "30",
                    "-f", "h264", "-i", str(tmp / "v.264"), "-f", "lavfi", "-i",
                    "aevalsrc=0.3*sin(2*PI*1000*t)*lt(mod(t\\,1)\\,0.05):s=48000:d=2",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "64k",
                    "-f", "mpegts", str(ts)], check=True)
    return ts, sides


def run_js(tmp: Path, body: str) -> dict:
    for name in ("ts.js", "sei.js"):
        (tmp / name.replace(".js", ".mjs")).write_text((WEB / name).read_text(encoding="utf-8"), encoding="utf-8")
    script = tmp / "t.mjs"
    script.write_text("import { demuxTS, isTS, TSDemuxer } from './ts.mjs';\nimport * as sei from './sei.mjs';\n"
                      "import { readFileSync } from 'fs';\n" + body + "\n", encoding="utf-8")
    out = subprocess.run([NODE, str(script)], capture_output=True, text=True, cwd=tmp)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def probe_pts(ts: Path, stream: str) -> list[int]:
    out = subprocess.run([FFPROBE, "-hide_banner", "-loglevel", "error", "-select_streams", stream,
                          "-show_entries", "packet=pts", "-of", "csv=p=0", str(ts)],
                         capture_output=True, text=True, check=True).stdout
    return [int(x.split(",")[0]) for x in out.split()]          # ffprobe's csv may end a row with ','


def test_demux_matches_ffmpeg(tmp_path):
    ts, sides = make_ts(tmp_path)
    got = run_js(tmp_path, """
const d = demuxTS(new Uint8Array(readFileSync('t.ts')));
const t = new sei.LevelTracker();
process.stdout.write(JSON.stringify({
  isTS: isTS(new Uint8Array(readFileSync('t.ts'))),
  video: d.video.map((v) => Buffer.from(v.data).toString('hex')), pts: d.video.map((v) => v.pts),
  dts: d.video.map((v) => v.dts), keys: d.video.map((v) => v.key),
  sides: d.video.map((v) => sei.readSide(v.data)),
  audio: d.audio.length, apts: d.audio.map((a) => a.pts), abytes: d.audio.map((a) => a.data.length),
  config: d.audioConfig && { ...d.audioConfig, description: Array.from(d.audioConfig.description) } }));""")
    assert got["isTS"]
    ext = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(ts), "-map", "0:v",
                          "-c", "copy", "-f", "h264", "-"], capture_output=True, check=True).stdout
    sp = sei.AccessUnitSplitter()
    ref = sp.feed(ext) + sp.flush()
    assert len(got["video"]) == len(ref) == 60
    for g, r in zip(got["video"], ref):
        assert sei.split_nals(bytes.fromhex(g)) == sei.split_nals(r)          # NAL for NAL
    assert got["pts"] == probe_pts(ts, "v") and got["dts"] == got["pts"]      # no B-frames
    assert [i for i, k in enumerate(got["keys"]) if k] == [0, 15, 30, 45]
    assert [None if s is None else (s["version"], s["level"], s["crc"]) for s in got["sides"]] == \
        [None if s is None else (s.version, s.level, s.crc) for s in sides]   # the messages survive
    apts = probe_pts(ts, "a")
    assert got["audio"] == len(apts) and max(abs(a - b) for a, b in zip(got["apts"], apts)) <= 1
    assert all(b > 0 for b in got["abytes"])
    assert got["config"] == {"sampleRate": 48000, "channels": 1, "objectType": 2, "description": [0x11, 0x88]}


def test_fuzz_never_throws(tmp_path):
    make_ts(tmp_path)
    got = run_js(tmp_path, """
const good = new Uint8Array(readFileSync('t.ts'));
let s = 11;
const rnd = (n) => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return (s >>> 8) % n; };
let runs = 0, frames = 0;
for (let it = 0; it < 3000; it++) {
  let b;
  const k = rnd(4);
  if (k === 0) { b = good.slice(0, rnd(good.length + 1)); }
  else if (k === 1) { b = good.slice(); for (let m = 0; m < 1 + rnd(200); m++) b[rnd(b.length)] = rnd(256); }
  else if (k === 2) { b = good.slice(rnd(1000)); for (let m = 0; m < 20; m++) b[rnd(b.length)] = 0x47; }
  else { b = new Uint8Array(188 * (1 + rnd(40))); for (let i = 0; i < b.length; i++) b[i] = [0x47, 0, 1, 0xff, 0x1b, 0x0f, rnd(256)][rnd(7)]; }
  const d = demuxTS(b);
  for (const v of d.video) sei.readSide(v.data);
  frames += d.video.length + d.audio.length;
  runs++;
}
process.stdout.write(JSON.stringify({ runs, frames }));""")
    assert got["runs"] == 3000 and got["frames"] > 1000


def test_chunked_equals_whole(tmp_path):
    """Live input: the stream in pieces of any size gives the same frames and audio as whole."""
    make_ts(tmp_path)
    got = run_js(tmp_path, """
const all = new Uint8Array(readFileSync('t.ts'));
const whole = demuxTS(all);
const key = (d) => JSON.stringify([d.video.map((v) => [Buffer.from(v.data).toString('hex'), v.pts, v.key]),
                                    d.audio.map((a) => [Buffer.from(a.data).toString('hex'), a.pts])]);
let s = 5;
const rnd = (n) => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return (s >>> 8) % n; };
const same = [];
for (const maxChunk of [1, 7, 188, 1000, 65536]) {
  const d = new TSDemuxer();
  const video = [], audio = [];
  let firstVideoAt = -1;
  for (let i = 0; i < all.length;) {
    const n = 1 + rnd(maxChunk);
    const r = d.push(all.subarray(i, i + n));
    video.push(...r.video); audio.push(...r.audio);
    i += n;
  }
  const r = d.flush();
  video.push(...r.video); audio.push(...r.audio);
  same.push(key({ video, audio }) === key(whole));
}
process.stdout.write(JSON.stringify({ same, frames: whole.video.length }));""")
    assert got["same"] == [True] * 5 and got["frames"] == 60
