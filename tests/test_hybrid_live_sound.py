"""Live sound (docs/PLAN_hybrid.md, phase 3): the sender puts it into the video's stream on the
frames' clock without touching the video, and the player keeps it on the picture's clock."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from nvc.hybrid import mpegts, sei

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "web" / "hybrid"), str(Path(__file__).resolve().parent)]
NODE, FFMPEG, FFPROBE = shutil.which("node"), shutil.which("ffmpeg"), shutil.which("ffprobe")
needs_tools = pytest.mark.skipif(None in (NODE, FFMPEG, FFPROBE), reason="needs node, ffmpeg, ffprobe")


@needs_tools
def test_sent_sound_is_on_the_frames_clock(tmp_path):
    """Through the real relay: with sound the video is the same, byte for byte and timestamp for
    timestamp; a sample captured with frame i has frame i's timestamp; the player's demuxer reads
    both."""
    import hybrid_live as hl
    from serve import Handler, make_server
    from test_hybrid_ts_js import make_ts, probe_pts, run_js
    make_ts(tmp_path)
    video = (tmp_path / "v.264").read_bytes()
    sp = sei.AccessUnitSplitter()
    aus = (sp.feed(video) + sp.flush()) * 2                       # 4 s
    server = make_server(0, tmp_path, tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sent = {}

    def send(name: str, audio: str | None) -> None:
        out = hl.LiveOut(f"http://127.0.0.1:{server.server_address[1]}/live/{name}", 30, audio, len(aus) / 30)
        t0 = time.perf_counter() + 0.1
        out.start(t0)
        for i, au in enumerate(aus):                              # the encoder's delay: 0.1 s
            time.sleep(max(0.0, t0 + i / 30 + 0.1 - time.perf_counter()))
            out(au)
        assert out.close() == 200 and out.audio_error is None
        sent[name] = bytes(Handler.live[name].data)
        (tmp_path / f"{name}.ts").write_bytes(sent[name])

    both = [threading.Thread(target=send, args=a) for a in (("plain", None), ("sound", "beeps"))]
    for t in both:
        t.start()
    for t in both:
        t.join()
    server.shutdown()

    def packets(data: bytes, pid: int) -> list[bytes]:
        return [k for k in mpegts.Packets()(data) if mpegts.pid(k) == pid]
    assert len(sent["sound"]) % mpegts.PACKET == 0
    assert packets(sent["sound"], 0x100) == packets(sent["plain"], 0x100)          # the video, untouched
    assert probe_pts(tmp_path / "sound.ts", "v") == [3000 * i for i in range(120)]
    apts = probe_pts(tmp_path / "sound.ts", "a")
    assert apts == [1920 * k for k in range(len(apts))] and apts[-1] >= 90000 * 4 - 3 * 1920
    pcm = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(tmp_path / "sound.ts"),
                          "-map", "0:a", "-ac", "1", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    loud = np.flatnonzero(np.abs(np.frombuffer(pcm, np.int16) / 32768) > 0.1)
    starts = loud[np.r_[True, np.diff(loud) > 24000]][1:]         # the beep at 0 is cut by the start
    assert len(starts) == 3 and np.abs(starts - 48000 * np.arange(1, 4)).max() < 48  # 1 ms
    got = run_js(tmp_path, """
const d = demuxTS(new Uint8Array(readFileSync('sound.ts')));
process.stdout.write(JSON.stringify({ v: d.video.map((x) => x.pts), a: d.audio.map((x) => x.pts), c: d.audioConfig }));""")
    assert got["v"] == [3000 * i for i in range(120)] and got["a"] == apts
    assert got["c"]["sampleRate"] == 48000 and got["c"]["channels"] == 2


@needs_tools
def test_joint_table_of_contents(tmp_path):
    """The rewritten PMT: a valid CRC, the video as before, the sound added."""
    from test_hybrid_ts_js import make_ts
    ts, _ = make_ts(tmp_path)
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(ts), "-map", "0:v", "-c", "copy",
                    "-f", "mpegts", str(tmp_path / "v.ts")], check=True)
    packets = mpegts.Packets()((tmp_path / "v.ts").read_bytes())
    table = mpegts.pmt_pid(next(k for k in packets if mpegts.pid(k) == 0))
    pmt = next(k for k in packets if mpegts.pid(k) == table)

    def section(k: bytes) -> bytes:
        s = 5 + k[4]
        return k[s:s + 3 + (((k[s + 1] & 0x0F) << 8) | k[s + 2])]
    new = mpegts.add_stream(pmt, 0x200)
    assert len(new) == mpegts.PACKET and new[:4] == pmt[:4]
    for k in (pmt, new):                                           # a section with its CRC sums to 0
        assert mpegts.crc32_mpeg(section(k)) == 0
    assert section(new)[3:-9] == section(pmt)[3:-4]
    assert section(new)[-9:-4] == bytes([0x0F, 0xE2, 0x00, 0xF0, 0x00])
    with pytest.raises(ValueError):
        mpegts.add_stream(b"\x47\x01\x00\x10" + bytes(184), 0x200)
    data = bytes(range(256)) * 5
    p = mpegts.Packets()
    assert b"".join(k for i in range(0, len(data), 77) for k in p(data[i:i + 77])) == data[:1128]


@needs_tools
def test_a_file_as_the_sound(tmp_path):
    """Any audio file: 48 kHz stereo, repeated to the stream's length."""
    import hybrid_live as hl
    wav = tmp_path / "a.wav"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=44100:duration=1", str(wav)], check=True)
    pcm = np.frombuffer(subprocess.run(hl.pcm_command(str(wav), 2.5), capture_output=True, check=True).stdout, np.int16)
    assert abs(len(pcm) // 2 - 120000) <= 1024
    left, right = pcm[::2], pcm[1::2]
    assert np.array_equal(left, right)
    for k in range(5):                                            # sound all the way, not only once
        assert np.abs(left[k * 24000 + 2000:(k + 1) * 24000 - 2000].astype(int)).max() > 1000


SOUND_JS = """
import { LiveSound, BeepFinder } from './livesound.mjs';
// a page clock, and an audio device whose clock runs `ppm` faster, is read with +-1 ms of noise and
// is heard `latency` s after a sample is played
const DUR = 1024 / 48000, TICKS = 1920;
function world({ ppm = 0, noise = 1, latency = 0.03 } = {}) {
  let s = 3;
  const w = { t: 5000, played: [], state: 'running', destination: {} };
  const heard = (t) => (t - 5000) / 1000 * (1 + ppm / 1e6) + 7;
  w.heard = heard;
  w.ctx = { get state() { return w.state; }, destination: {},
    get currentTime() { return heard(w.t) + latency; },
    getOutputTimestamp: () => { s = (Math.imul(s, 1103515245) + 12345) >>> 0;
      return { contextTime: heard(w.t) + (((s >>> 8) % 2001) / 1000 - 1) * noise / 1000, performanceTime: w.t }; },
    createBufferSource: () => ({ connect() {}, start(when, from) { w.played.push({ when, from, pts: this.buffer.pts }); } }) };
  w.sound = new LiveSound(w.ctx, () => w.t);
  return w;
}
const buf = (pts) => ({ pts, duration: DUR });
// a live stream: AAC frame k arrives 200 ms before the picture with its timestamp is due
function stream(w, seconds, { skip = () => false, offsets = null, onFrame = () => {} } = {}) {
  const due = (pts) => 6000 + pts / 90;
  w.sound.start(due);
  for (let k = 0; k * DUR < seconds; k++) {
    w.t = due(k * TICKS) - 200;
    onFrame(k, w);
    if (!skip(k)) w.sound.push(k * TICKS, buf(k * TICKS));
    if (offsets) { const pts = k * TICKS - 90 * 200; const v = w.sound.heardAgo(pts); if (v !== null) offsets.push(v); }
  }
  return due;
}
// `when` is when the frame's sample `from` is played, so its first sample belongs at when - from
const end = (p) => p.when - p.from + DUR;
const abutting = (p) => p.slice(1).filter((x, i) => Math.abs(x.when - end(p[i])) > 1e-9).length;
"""


def run_sound(tmp: Path, body: str) -> dict:
    (tmp / "livesound.mjs").write_text((ROOT / "web/hybrid/livesound.js").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp / "s.mjs").write_text(SOUND_JS + body, encoding="utf-8")
    out = subprocess.run([NODE, str(tmp / "s.mjs")], capture_output=True, text=True, cwd=tmp)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_tools
def test_sound_is_heard_when_its_picture_is_due(tmp_path):
    got = run_sound(tmp_path, """
const w = world(), offsets = [];
const due = stream(w, 60, { offsets });
const err = w.played.map((p) => 1000 * (p.when - p.from - w.heard(due(p.pts))));
process.stdout.write(JSON.stringify({ counts: w.sound.counts, breaks: abutting(w.played), n: w.played.length,
  err: [Math.min(...err), Math.max(...err)], off: [Math.min(...offsets), Math.max(...offsets)], first: w.sound.first }));""")
    c = got["counts"]
    assert c["late"] == c["missing"] == c["steps"] == 0 and got["breaks"] == 0
    assert c["skipped_at_join"] == 9 and got["first"] == 9 * 1920 and c["played"] == got["n"] == 2804
    assert max(map(abs, got["err"])) < 1.0                         # placed within the readings' noise
    assert max(map(abs, got["off"])) < 2.0                         # and measured there, frame by frame


@needs_tools
def test_a_drifting_audio_clock_steps_back_into_place(tmp_path):
    """300 ppm fast or slow for 5 minutes is 90 ms: without the steps the sound would be that far off."""
    got = run_sound(tmp_path, """
const out = [];
for (const ppm of [300, -300]) {
  const w = world({ ppm }), offsets = [];
  const due = stream(w, 300, { offsets });
  const err = w.played.map((p) => 1000 * (p.when - p.from - w.heard(due(p.pts))));
  const overlaps = w.played.slice(1).filter((x, i) => x.when < end(w.played[i]) - 1e-9).length;
  out.push({ counts: w.sound.counts, breaks: abutting(w.played), overlaps, err: Math.max(...err.map(Math.abs)),
             off: Math.max(...offsets.map(Math.abs)) });
}
process.stdout.write(JSON.stringify(out));""")
    for g in got:
        assert 8 <= g["counts"]["steps"] <= 10 and g["counts"]["late"] == 0 and g["overlaps"] == 0
        assert g["breaks"] <= g["counts"]["steps"] and g["err"] < 11.5 and g["off"] < 13


@needs_tools
def test_holes_late_sound_and_a_late_click(tmp_path):
    got = run_sound(tmp_path, """
const r = {};
{ const w = world(); stream(w, 10, { skip: (k) => k === 100 || k === 101 }); r.hole = w.sound.counts;
  const p = w.played.find((x) => x.pts === 102 * TICKS), q = w.played.find((x) => x.pts === 99 * TICKS);
  r.holeGap = p.when - q.when; }
{ const w = world(); const due = stream(w, 5); w.t = due(400 * TICKS) + 50; w.sound.push(235 * TICKS, buf(235 * TICKS));
  r.late = w.sound.counts; }
{ const w = world(); w.state = 'suspended'; stream(w, 10, { onFrame: (k, w) => { if (k === 200) w.state = 'running'; } });
  r.click = w.sound.counts; r.clickFirst = w.sound.first / TICKS; }
{ const w = world(); w.sound.push(0, buf(0)); r.waits = [w.played.length, w.sound.waiting.length]; r.none = w.sound.heardAgo(0); }
{ const b = new BeepFinder(); const x = new Float32Array(48000 * 3);
  for (let i = 0; i < x.length; i++) if (i % 48000 >= 100 && i % 48000 < 2500) x[i] = 0.3 * Math.sin(2 * Math.PI * i / 48);
  for (let i = 0; i < x.length; i += 1024) b.push(900000 + i * 90000 / 48000, x.subarray(i, i + 1024), 48000);
  r.beeps = b.starts; }
process.stdout.write(JSON.stringify(r));""")
    assert got["hole"]["missing"] == 2 and got["hole"]["late"] == 0
    assert abs(got["holeGap"] - 3 * 1024 / 48000) < 0.002          # the rest stays in its place
    assert got["late"]["late"] == 1
    assert got["click"]["late"] == 0 and got["clickFirst"] == 209  # ten readings after the click
    assert got["waits"] == [0, 1] and got["none"] is None
    assert np.abs(np.array(got["beeps"]) - (900000 + 90000 * np.arange(3) + 187.5)).max() < 30


def test_the_live_sound_verdict():
    import hybrid_live_check as hc
    frames = [{"pts": 3000 * i, "drawn": 1.0, "after_sound_ms": 1.0} for i in range(300, 2100)]
    sound = {"first_pts": 900000, "last_pts": 6300000, "output_latency_s": 0.03,
             "counts": {"played": 2812, "late": 0, "missing": 0, "steps": 0, "skipped_at_join": 0},
             "beeps": [90000 * k + 9 for k in range(10, 70)]}
    report = {"frames_drawn": 1800, "missing_between": 0, "end_to_end_s": {"median": 0.53},
              "counts": {"late": 0, "crc_mismatch": 0}}

    def judge(player=None, rep=None, **snd):
        return hc.judge_sound({"frames": player or frames, "sound": {**sound, **snd}}, {**report, **(rep or {})})
    ok = judge()
    assert ok["passed"] and ok["beeps_expected"] == ok["beeps_found"] == 59 and ok["sound_s"] == 60

    def spoilt(n, v):
        return [{**f, "after_sound_ms": v} if i < n else f for i, f in enumerate(frames)]
    assert judge(spoilt(80, 20.0))["passed"] and not judge(spoilt(100, 20.0))["passed"]       # 95% within 7 ms
    assert judge(spoilt(1, 39.0))["passed"] and not judge(spoilt(1, 41.0))["passed"]          # sound early
    assert judge(spoilt(1, -59.0))["passed"] and not judge(spoilt(1, -61.0))["passed"]        # sound late
    assert not judge(spoilt(1, None))["bars"]["in_time"]                                      # not measured
    for bad in ({"late": 1}, {"missing": 1}):
        assert not judge(counts={**sound["counts"], **bad})["bars"]["no_breaks"]
    assert not judge(beeps=sound["beeps"][:30] + sound["beeps"][31:])["bars"]["right_sound"]
    assert not judge(beeps=[b + 540 for b in sound["beeps"]])["bars"]["right_sound"]          # 6 ms off
    assert not judge(beeps=sorted(sound["beeps"] + [90000 * 30 + 45000]))["bars"]["right_sound"]
    for bad in ({"end_to_end_s": {"median": 0.61}}, {"missing_between": 1},
                {"counts": {"late": 18, "crc_mismatch": 0}}, {"counts": {"late": 0, "crc_mismatch": 1}}):
        assert not judge(rep=bad)["bars"]["picture_no_worse"]
    assert not judge(last_pts=900000 + 90000 * 50)["passed"]                                  # too short
    assert not judge(first_pts=None)["passed"]
