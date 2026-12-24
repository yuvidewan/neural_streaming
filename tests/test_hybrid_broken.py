"""Damaged streams (docs/PLAN_hybrid.md, "Broken streams", R20): the player's reading and recovery code
under Node (web/hybrid/intake.js, ts.js; the browser's part is web/hybrid/broken.html), the relay
(web/hybrid/serve.py) and the sender's SEI reader."""

from __future__ import annotations

import http.client
import json
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from nvc.hybrid import sei

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "hybrid"
for p in (WEB, ROOT / "scripts", ROOT / "tests"):
    sys.path.insert(0, str(p))
NODE, FFMPEG = shutil.which("node"), shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(None in (NODE, FFMPEG, shutil.which("ffprobe")), reason="needs node, ffmpeg, ffprobe")


@pytest.fixture(scope="module")
def streams(tmp_path_factory):
    from test_hybrid_ts_js import make_ts
    tmp = tmp_path_factory.mktemp("broken")
    ts, _ = make_ts(tmp)
    other = tmp / "other.ts"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=96x80:r=30", "-frames:v", "20",
                    "-c:v", "libx264", "-bf", "0", "-g", "10", "-f", "mpegts", str(other)], check=True)
    return ts, other


def node(tmp: Path, body: str, *args: str) -> dict:
    script = tmp / "t.mjs"
    script.write_text("import { readFileSync } from 'node:fs';\nimport assert from 'node:assert/strict';\n" + "".join(
        f"import {{ {names} }} from {json.dumps((WEB / f).as_uri())};\n" for names, f in (
            ("TSDemuxer, isTS", "ts.js"), ("Timeline, Reader, Intake, Trust, SoundIntake", "intake.js"), ("Rng, damage, jump, join, pidOf", "damage.js"))) + body, encoding="utf-8")
    out = subprocess.run([NODE, str(script), *args], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout or "null")


def test_damaged_streams_play_on(streams):
    """No exception, every one finishes, little is held back, and from the first keyframe behind the
    damage on every picture is there, right, filtered and in its place."""
    out = subprocess.run([NODE, str(WEB / "broken_node.mjs"), str(streams[0]), "0", "4500", str(streams[1])],
                         capture_output=True, text=True, timeout=100)
    assert out.returncode == 0, out.stderr[-1500:]
    r = json.loads(out.stdout)
    for part in ("exact", "picky", "failing"):
        assert r[part]["cases"] == 1500 and not r[part]["unfinished"] and not r[part]["failures"], r[part]["failures"][:3]
        assert r[part]["held"] < 16 << 20
    assert r["exact"]["checked"] > 1400 and r["picky"]["checked"] > 1400
    assert r["picky"]["decoder_errors"] > 500 and r["failing"]["decoder_errors"] > 500     # the decoders did fail
    assert r["exact"]["wrong_shown"] > 3000                                                # and the damage did damage
    assert len(r["exact"]["kinds"]) == 16


def test_a_damaged_correction_is_never_used(tmp_path, streams, monkeypatch):
    """The same with corrections of the last layer in the messages (docs/PLAN_more_savings.md, step 2b): no
    picture is filtered with another correction than the sender's."""
    import hybrid_broken as hb
    monkeypatch.chdir(ROOT)
    ts = tmp_path / "corrections.ts"
    hb.small(ts, 160, 96, 75, 2, corrections=True, source=("-f", "lavfi", "-i", "testsrc2=s=320x192:r=30"))
    out = subprocess.run([NODE, str(WEB / "broken_node.mjs"), str(ts), "0", "3000", str(streams[1])], capture_output=True, text=True, timeout=100)
    assert out.returncode == 0, out.stderr[-1500:]
    r = json.loads(out.stdout)
    for part in ("exact", "picky", "failing"):
        assert r[part]["cases"] == 1000 and not r[part]["unfinished"] and not r[part]["failures"], r[part]["failures"][:3]
        assert r[part]["wrong_correction"] == 0 and r[part]["corrected"] > 20000
    assert r["exact"]["kinds"]["messages"]["cases"] > 50


def test_a_false_table_or_an_endless_picture_does_no_harm(tmp_path, streams):
    node(tmp_path, """
const bytes = new Uint8Array(readFileSync(process.argv[2])), P = 188;
const d = new TSDemuxer(); d.push(bytes.subarray(0, 40 * P));
const video = d.videoPid, audio = d.audioPid; assert(video > 0 && audio > 0);
const pmt = [0, 1, 2, 3].map((k) => bytes.slice(k * P, (k + 1) * P)).find((b) => pidOf(b, 0) >= 0x1000);
const other = pmt.slice(); let k = 1;                    // the video's PID in it changed, its CRC not
while (other[k - 1] !== 0x1b || ((other[k] & 0x1f) << 8 | other[k + 1]) !== video) k++;
other[k + 1] ^= 1;
d.push(other); assert.equal(d.videoPid, video);
// packets that never start a new picture: dropped at 8 MB, not collected for ever
const more = bytes.slice(4 * P, 5 * P); let cc = d.counters.get(video).cc, most = 0;
more[1] = video >> 8; more[2] = video & 255; more[3] = 0x10;
const many = new Uint8Array(1000 * P);
for (let r = 0; r < 120; r++) {
  for (let i = 0; i < 1000; i++) { more[3] = 0x10 | (cc = (cc + 1) & 15); many.set(more, i * P); }
  d.push(many); most = Math.max(most, ...[...d.pending.values()].map((x) => x.bytes));
}
assert(most > 1 << 20 && most < 9 << 20, `${most}`);
// junk that looks like a packet start
const whole = (b) => { const r = new Reader(); return r.push(b).concat(r.flush()).filter((x) => x.video).length; };
const junk = new Uint8Array(500).fill(1); junk[100] = junk[288] = 0x47; junk[101] = video >> 8; junk[102] = video & 255; junk[103] = 0x10 | ((d.counters.get(video).cc + 7) & 15);
assert.equal(whole(join([junk, bytes])), whole(bytes));
const e = new TSDemuxer(); e.push(bytes.subarray(0, 40 * P)); e.push(join([junk, bytes.subarray(40 * P)]));
assert.equal(e.lost, 0);                                 // nothing was lost, and no false packet was counted
assert(isTS(bytes) && isTS(bytes.subarray(77)) && !isTS(new Uint8Array(5000)) && !isTS(new Uint8Array(0)));
""", str(streams[0]))


def test_a_picture_without_its_beginning_counts_as_damaged(tmp_path, streams):
    """One wrong bit in the length of a PES header, and the reader skipped 64 bytes of the picture, the side
    message among them, without a sign (found by the 100,000 damaged streams of step 2b, 2026-12-24)."""
    node(tmp_path, """
const bytes = new Uint8Array(readFileSync(process.argv[2])), P = 188;
const read = (b) => { const r = new Reader(); return r.push(b).concat(r.flush()).filter((x) => x.video); };
const good = read(bytes); assert(good.every((x) => !x.damaged));
let tried = 0;
for (const n of [3, 7, 11]) for (const bit of [1, 2, 4, 32, 64]) {
  const b = bytes.slice(), i = (good[n].at - 1) * P, p = i + 4 + (b[i + 3] & 0x20 ? 1 + b[i + 4] : 0);
  assert(b[p] === 0 && b[p + 1] === 0 && b[p + 2] === 1);
  b[p + 8] ^= bit;
  const got = read(b);
  if (got.length === good.length) { tried++; assert.deepEqual(got.map((x) => x.damaged), good.map((_, k) => k === n)); }
}
assert(tried >= 9, `${tried}`);
""", str(streams[0]))


def test_a_stretch_that_comes_twice_is_noticed(tmp_path, streams):
    """16 packets of the picture's stream repeated: their counters fit, their timestamps do not (found by the
    100,000 damaged streams of step 2b, 2026-12-24). Noticed once, where the repetition begins."""
    node(tmp_path, """
const bytes = new Uint8Array(readFileSync(process.argv[2])), P = 188;
const read = (b) => { const r = new Reader(); return [r.push(b).concat(r.flush()).filter((x) => x.video), r]; };
const [good] = read(bytes), d = new TSDemuxer(); d.push(bytes.subarray(0, 40 * P));
const packets = bytes.length / P, mine = (k) => pidOf(bytes, k * P) === d.videoPid;
let tried = 0;
for (let from = good[5].at - 1; from < packets - 60 && tried < 40; from++) {
  if (!mine(from)) continue;
  let to = from, n = 0;
  while (n < 16) if (mine(to++)) n++;
  const starts = good.filter((x) => x.at - 1 >= from && x.at - 1 < to).length;
  if (!starts) continue;
  const [got, r] = read(join([bytes.subarray(0, to * P), bytes.subarray(from * P, to * P), bytes.subarray(to * P)]));
  assert.equal(got.length, good.length + starts);
  assert.equal(got.filter((x) => x.repeated).length, starts);
  assert.equal(got.filter((x) => x.damaged).length, 1);
  assert(!r.timeline.reorders);
  tried++;
}
assert(tried === 40, `${tried}`);
// a damaged timestamp that a later picture really has is no repetition
const r = new Reader(), times = [0, 3000, 30000, 9000, 12000, 15000, 18000, 21000, 24000, 27000, 30000, 33000];
const units = r._ordered({ video: times.map((pts, i) => ({ data: new Uint8Array(1), pts, key: false, damaged: false, at: i, next: times[i + 1] ?? null })), audio: [] }, null);
assert(units.every((x) => !x.repeated));
""", str(streams[0]))


def test_the_clock_of_a_damaged_stream(tmp_path):
    node(tmp_path, """
const run = (list, live = false) => { const t = new Timeline(); return [list.map((x, i) => t.video(x, false, live ? list[0] + 3000 * i : null, i + 1 < list.length ? list[i + 1] : null)), t]; };
const even = (n, a = 5000, s = 3000) => Array.from({ length: n }, (_, i) => a + s * i);
assert.deepEqual(run(even(50))[0], even(50));                                            // untouched
const w = 2 ** 33; assert.deepEqual(run(even(50, w - 30000).map((x) => x % w))[0], even(50, w - 30000));   // 26.5 h are over
const one = even(50); one[20] = 7e9; assert.deepEqual(run(one)[0], even(50));             // one is damaged
const none = even(50); none[20] = null; assert.deepEqual(run(none)[0], even(50));
const slow = even(20, 0, 90000), s = run(slow)[0]; assert.deepEqual(s.slice(5), slow.slice(5));           // 1 picture/s
const b = [0, 9000, 3000, 6000, 18000, 12000, 15000]; assert.deepEqual(run(b)[0], b);     // B-frames
const lost = even(50).filter((_, i) => i < 10 || i > 40); assert.deepEqual(run(lost)[0].slice(12), lost.slice(12));
for (const live of [false, true]) {                                                      // the sender started again
  const j = even(30).concat(even(30, 4e9)), [p] = run(j, live);
  p.forEach((x, i) => { if (i) assert(x - p[i - 1] === 3000, `${i} ${x - p[i - 1]}`); });
}
// nearly all of the first ones damaged, the first of them only a little: the clock comes back to where it was
const early = even(60, 127920); [163708, 304389, 4548068374, 7211352168, null, 244832, 5698755542, null, 78395, 8589907541, null, 2324707542].forEach((x, i) => { if (x !== null) early[i + 1] = x; });
assert.deepEqual(run(early)[0].slice(20), even(60, 127920).slice(20));
// pictures are missing for more than half a second: noticed at the first one behind them, not at the next
const gaps = (list) => { const t = new Timeline(); return list.map((x, i) => { t.video(x, false, null, i + 1 < list.length ? list[i + 1] : null); return t.hole ? i : -1; }).filter((i) => i >= 0); };
assert.deepEqual(gaps(even(50).filter((_, i) => i < 10 || i > 28)), [10]);
assert.deepEqual(gaps(even(80).filter((_, i) => i < 10 || (i > 28 && i !== 30 && i < 40) || i > 60)), [10, 11, 20]);
assert.deepEqual(gaps(even(50).filter((_, i) => i < 10 || i > 14)), [10]);
assert.deepEqual(gaps(one), []); assert.deepEqual(gaps(even(50)), []);
const t = new Timeline(); const rng = new Rng(3);                                        // live: never far ahead
for (let i = 0, now = 0; i < 20000; i++, now += 3000) assert(t.video(rng.next() < 0.5 ? Math.floor(rng.next() * w) : now + i * 700, false, now) <= now + 90000);
""")


def test_a_decoder_that_fails_or_falls_silent(tmp_path):
    node(tmp_path, """
globalThis.EncodedVideoChunk = class { constructor(x) { Object.assign(this, x); } };
const sps = [0, 0, 0, 1, 0x67, 66, 0, 30, 0, 0, 0, 1, 0x65, 1], unit = (key, n) => ({ key, pts: n * 3000, n, data: Uint8Array.from(key ? sps : [0, 0, 0, 1, 0x41, n]) });
let made = [], clock = 0;
const make = (output, error) => { const d = { state: "configured", decodeQueueSize: 0, got: [], output, error, configure() {}, decode(c) { this.got.push(c.timestamp); }, close() { this.state = "closed"; }, flush: async () => {} }; made.push(d); return d; };
const picture = (d, id) => d.output({ timestamp: id, close() {} });
const intake = new Intake(make, {}, { now: () => clock });
intake.feed(unit(false, 0)); assert.equal(made.length, 0);                               // waits for a keyframe
for (let n = 1; n <= 3; n++) intake.feed(unit(n === 1 || n === 3, n));
picture(made[0], 1); let p = intake.next(); assert(p.broken && p.unit.n === 1);
made[0].error(new Error("bad")); assert.equal(made[0].state, "closed");                  // unit 2 is bad, keyframe 3 is not
assert.equal(made.length, 2); picture(made[1], made[1].got[0]); p = intake.next(); assert(p.unit.n === 3 && p.broken);
picture(made[0], 2); assert.equal(intake.next(), null);                                  // too late, from the old one
intake.feed(unit(false, 4)); intake.feed(unit(false, 5)); picture(made[1], made[1].got[2]);
assert(intake.next().broken);                                                            // 4 never came
made[1].decodeQueueSize = 4; intake.feed(unit(false, 6)); assert(!intake.room()); clock += 6000; intake.check();
assert(intake.room() && made[1].state === "closed");                                     // silent for 6 s
intake.feed(unit(true, 7)); assert.equal(made.length, 3);
made[2].error(new Error("bad")); assert.equal(made.length, 4);                           // perhaps an earlier unit's fault
assert(!intake.reorders);                                                                // given again is not reordered
made[3].error(new Error("bad")); assert.equal(made.length, 4);                           // no: not for ever
const t = new Trust();
assert(!t.picture(true, false, null, false) && t.picture(true, false, true, true) && t.picture(false, false, null, false));
assert(!t.picture(false, true, null, false) && !t.picture(false, false, true, true));    // damage: a right picture is not enough
assert(!t.picture(true, false, true, false) && !t.picture(true, false, false, true) && t.picture(true, false, true, true));
assert(!t.picture(false, false, false, true) && t.picture(false, false, true, true));    // R12, without known damage
const c = { sampleRate: 48000 }; let sounds = 0;
const s = new SoundIntake(() => { if (sounds++ < 2) throw new Error("no"); return { state: "configured", decode() {}, flush: async () => {}, close() {} }; });
for (let i = 0; i < 5; i++) s.feed(() => ({}), c, 1920 * i); assert(sounds === 3 && s.counts.decoder_errors === 2);
s.feed(() => ({}), c, 1920 * 7); assert(sounds === 4);                                  // a gap: a new decoder
""")


def test_the_relay_reads_damaged_streams(streams):
    import hybrid_broken
    got = hybrid_broken.relay(1500, 1, streams[0].read_bytes())
    assert got["inputs"] == 1500 and got["with_keyframes"] > 700


def test_a_malformed_upload_gets_an_error_and_the_relay_goes_on(tmp_path, streams):
    import serve
    server = serve.make_server(0, tmp_path, tmp_path)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def raw(data: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(data)
            s.shutdown(socket.SHUT_WR)
            got = b""
            while b := s.recv(4096):
                got += b
            return got
    chunked = b"POST /live/x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
    for bad in (b"zz\r\n", b"-5\r\nabcde\r\n", b"ffffffffffffffff\r\nabc", b"\r\n", b"3\r\nabcdef\r\n", b"3\r\nab", b"5" * 5000):
        assert b" 400 " in raw(chunked + bad), bad[:20]
        assert serve.Handler.live["x"].done                  # its viewers are let go
    for head in (b"Content-Length: abc", b"Content-Length: -1", b"Content-Length: 3", "Content-Length: \u00b2".encode("latin-1")):
        assert b" 400 " in raw(b"POST /result?name=r HTTP/1.1\r\n" + head + b"\r\n\r\n{{{"), head
    assert b" 400 " in raw(b"POST /result?name=r HTTP/1.1\r\nContent-Length: 200000\r\n\r\n" + b"[" * 200000)
    data = streams[0].read_bytes()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/live/x", body=data)
    assert c.getresponse().status == 200
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/live/x.ts")
    assert data.endswith(c.getresponse().read()[-5000:])
    server.shutdown()


def test_the_relay_does_not_keep_a_long_stream_whole(tmp_path, streams, monkeypatch):
    import serve
    monkeypatch.setattr(serve.LiveStream, "KEEP", 60000)
    data = streams[0].read_bytes()
    s = serve.LiveStream()
    for i in range(0, len(data), 1000):
        s.append(data[i:i + 1000])
        assert len(s.data) <= 61000
        assert all(s.data[k] == 0x47 and s.data[k + 5] & 0x40 for k in s.keyframes)
    assert s.gone + len(s.data) == len(data) and s.keyframes
    # a viewer that was left behind goes on at a keyframe instead of failing
    server = serve.make_server(0, tmp_path, tmp_path)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    live = serve.Handler.live["slow"] = serve.LiveStream()
    live.append(data[:188 * 40])
    got = b""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/live/slow.ts")
    r = c.getresponse()
    with live.cond:                                          # the viewer cannot read meanwhile
        for i in range(188 * 40, len(data), 1000):
            live.append(data[i:i + 1000])
    live.finish()
    got = r.read()
    assert got.endswith(data[-5000:]) and len(got) % 188 == 0 and len(got) < len(data)
    server.shutdown()


def test_the_senders_sei_reader_never_throws():
    rng = random.Random(4)
    good = sei.sei_nal(6, 9, 0x12345678)
    found = 0
    for i in range(20000):
        b = bytearray(good + b"\x00\x00\x01\x65\x88") if i % 2 else bytearray(rng.choice((0, 0, 0, 1, 1, 6, 5, 255, rng.randrange(256))) for _ in range(40))
        for _ in range(rng.randrange(3)):
            b[rng.randrange(len(b))] = rng.choice((0, 1, rng.randrange(256)))
        b = bytes(b[:rng.randrange(len(b) + 1)]) if i % 3 == 0 else bytes(b)
        assert all(sei.split_nals(b)) and isinstance(sei.is_idr(b), bool)
        found += sei.read_side(b) is not None
    assert found > 2000
