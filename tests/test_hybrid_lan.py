"""The relay's mode for a second device on the same network (web/hybrid/serve.py --lan), and the
real network test's verdict (scripts/hybrid_live_check.py --network). Everything on 127.0.0.1."""

from __future__ import annotations

import http.client
import json
import shutil
import socket
import ssl
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "web" / "hybrid")]
KEY = "0123456789ab"


@pytest.fixture(scope="module")
def lan(tmp_path_factory):
    if shutil.which("openssl") is None:
        pytest.skip("needs openssl")
    import serve
    tmp = tmp_path_factory.mktemp("lan")
    (tmp / "scratch").mkdir()
    (tmp / "scratch" / "private.txt").write_text("private")
    cert, key = serve.make_certificate(tmp, "127.0.0.1")
    home = serve.make_server(0, tmp / "scratch", tmp)
    server = serve.make_lan_server("127.0.0.1", 0, cert, key, tmp, KEY, "/hybrid/player.html?live=/live/x.ts")
    for s in (home, server):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    context = ssl.create_default_context(cafile=str(cert))      # also checks the address in it

    def ask(method: str, path: str, body: bytes | None = None, key: str | None = KEY, headers=None):
        c = http.client.HTTPSConnection("127.0.0.1", server.server_address[1], context=context, timeout=20)
        c.request(method, path, body, {**({"Cookie": f"key={key}"} if key else {}), **(headers or {})})
        r = c.getresponse()
        out = r.status, r.read(), r
        c.close()
        return out
    yield {"ask": ask, "home": home.server_address[1], "port": server.server_address[1], "tmp": tmp, "serve": serve}
    for s in (home, server):
        s.shutdown()


def test_nothing_without_the_key(lan):
    ask = lan["ask"]
    for path in ("/", "/hybrid/player.html", "/live/x.ts", "/clock", "/?key=", "/?key=0123456789aa", "/scratch/private.txt"):
        for key in (None, "", "0123456789aa", KEY + "0"):
            assert ask("GET", path, key=key)[0] == 403, (path, key)
    assert ask("POST", "/result?name=lan_x", b"{}", key=None)[0] == 403
    assert ask("POST", "/live/x", b"abc", key=None)[0] == 403
    code, _, r = ask("GET", f"/?key={KEY}", key=None)
    assert code == 303 and r.headers["Location"] == "/hybrid/player.html?live=/live/x.ts"
    cookie = r.headers["Set-Cookie"]
    assert cookie.startswith(f"key={KEY};") and all(w in cookie for w in ("Secure", "HttpOnly", "SameSite=Strict"))
    with pytest.raises(ValueError):
        lan["serve"].make_lan_server("127.0.0.1", 0, lan["tmp"] / "cert.pem", lan["tmp"] / "key.pem", lan["tmp"], "")


def test_with_the_key_only_what_the_player_needs(lan):
    ask = lan["ask"]
    web = ROOT / "web" / "hybrid"
    names = ["player.html", "player.js", "source.js", "mp4.js", "filter.js", "correction.js", "sei.js", "ts.js", "intake.js", "livesound.js", "plain.js", "models.json"]
    folders = {v["folder"] for v in json.loads((web / "models.json").read_text(encoding="utf-8"))["versions"].values()}
    for n in names + [f"{f}/{x}" for f in sorted(folders) for x in ("filter.json", "filter.bin")]:
        code, body, _ = ask("GET", f"/hybrid/{n}")
        assert code == 200 and body == (web / n).read_bytes(), n
    # every module the player loads is on the list
    import re
    seen, todo = set(), ["player.js"]
    while todo:
        n = todo.pop()
        seen.add(n)
        todo += [m for m in re.findall(r'from "\./([a-z0-9_]+\.js)"', (web / n).read_text(encoding="utf-8")) if m not in seen]
    assert seen <= set(names)
    for path in ("/", "/hybrid/", "/hybrid", "/hybrid/serve.py", "/hybrid/bench.html", "/scratch/private.txt",
                 "/scratch/", "/hybrid/../hybrid/serve.py", "/hybrid/%2e%2e/index.html", "/hybrid/model_light/",
                 "/hybrid/player.html/", "/live/../clock", "/result", "//hybrid/serve.py"):
        assert ask("GET", path)[0] == 404, path
    assert ask("HEAD", "/hybrid/player.html")[0] == 405
    before = time.time() * 1000
    code, body, _ = ask("GET", "/clock")
    assert code == 200 and before - 1 <= json.loads(body)["ms"] <= time.time() * 1000 + 1


def test_it_only_takes_the_players_report(lan):
    ask, tmp = lan["ask"], lan["tmp"]
    assert ask("POST", "/live/evil", b"abc")[0] == 400 and "evil" not in lan["serve"].Handler.live
    for path in ("/result?name=h3", "/result", "/result?name=lan_/../x", "/elsewhere?name=lan_x"):
        assert ask("POST", path, b"{}")[0] == 400, path
    big = str(9 * 1024 * 1024)
    assert ask("POST", "/result?name=lan_big", b"", headers={"Content-Length": big})[0] == 400
    assert ask("POST", "/result?name=lan_ok", b'{"a": 1}')[0] == 200
    assert sorted(p.name for p in tmp.glob("web_*.json")) == ["web_lan_ok.json"]


def test_a_silent_caller_blocks_nobody_and_the_stream_is_the_same(lan):
    ask = lan["ask"]
    silent = [socket.create_connection(("127.0.0.1", lan["port"])) for _ in range(5)]     # no handshake
    packet = bytes([0x47, 0x1F, 0xFF, 0x10]) + bytes(184)
    c = http.client.HTTPConnection("127.0.0.1", lan["home"], timeout=20)
    c.request("POST", "/live/same", packet * 500)
    assert c.getresponse().read() == b"ok"
    assert ask("GET", "/live/same.ts")[:2] == (200, packet * 500)
    assert ask("GET", "/live/none.ts")[0] == 404
    for s in silent:
        s.close()


def _case():
    fps, n = 30, 1900
    frames = [{"pts": 3000 * i, "arrival": 5000.0 + i * 1000 / 30 + 250, "ready": 5000.0 + i * 1000 / 30 + 270,
               "due": 5000.0 + i * 1000 / 30 + 550, "drawn": 5000.0 + i * 1000 / 30 + 551, "after_sound_ms": 1.0}
              for i in range(n)]
    clock = {"before": {"offset_ms": 1000.0, "rtt_ms": 6.0, "at": 4000.0}, "after": {"offset_ms": 1000.0, "rtt_ms": 8.0, "at": 70000.0}}
    player = {"frames": frames, "clock": clock, "hidden_during_run": False}
    report = {"fps": fps, "frames_drawn": n, "missing_between": 0, "counts": {"crc_mismatch": 0, "late": 0},
              "end_to_end_s": {"median": 0.55, "max": 0.6},
              "sound": {"bars": {"in_time": True, "no_breaks": True, "right_sound": True}, "sound_s": 62.0,
                        "counts": {"played": 2900, "late": 0, "missing": 0}}}
    return player, report


def test_the_network_verdict():
    import hybrid_live_check as hc

    def judge(player=None, sound=None, **rep):
        p, r = _case()
        return hc.judge_network({**p, **(player or {})}, {**r, **rep, "sound": {**r["sound"], **(sound or {})}})

    def late(count, arrival=None):
        frames = _case()[0]["frames"]
        return {"frames": [{**f, "late": True, **({"arrival": f["due"] + 5} if arrival else {})} if i < count else f
                           for i, f in enumerate(frames)]}
    ok = judge()
    assert ok["passed"] and ok["valid"] and ok["clock_error_ms"] == 4.0
    assert judge(late(18))["passed"] and not judge(late(19))["passed"]
    assert judge(late(10, True))["late_by_network"] == 10 and judge(late(10))["late_by_device"] == 10
    for bad in ({"end_to_end_s": {"median": 0.71, "max": 0.8}}, {"end_to_end_s": {"median": 0.5, "max": 2.0}},
                {"missing_between": 1}, {"counts": {"crc_mismatch": 1, "late": 0}}):
        assert judge(**bad)["valid"] and not judge(**bad)["passed"]
    assert judge(sound={"counts": {"played": 2900, "late": 29, "missing": 0}})["passed"]
    for s in ({"counts": {"played": 2900, "late": 30, "missing": 0}}, {"counts": {"played": 2900, "late": 0, "missing": 1}},
              {"bars": {"in_time": False, "right_sound": True}}, {"bars": {"in_time": True, "right_sound": False}}):
        assert judge(sound=s)["valid"] and not judge(sound=s)["passed"]
    slow = {"before": {"offset_ms": 0, "rtt_ms": 6, "at": 0}, "after": {"offset_ms": 0, "rtt_ms": 52, "at": 1}}
    for p in ({"clock": None}, {"clock": slow}, {"hidden_during_run": True}):
        assert not judge(p)["valid"] and not judge(p)["passed"]
    assert not judge(frames_drawn=1700)["valid"] and not judge(sound={"sound_s": 50.0})["valid"]


def test_the_viewers_times_on_the_senders_clock(tmp_path, monkeypatch):
    """A viewer whose clock is 1 s behind and drifts by 100 ms over the run."""
    import hybrid_live_check as hc
    there = hc.to_server({"before": {"offset_ms": 1000.0, "at": 0.0}, "after": {"offset_ms": 1100.0, "at": 60000.0}})
    assert there(0.0) == 1000.0 and there(30000.0) == 31050.0 and there(60000.0) == 61100.0
    assert hc.to_server(None)(5.0) == 5.0
    player, _ = _case()
    sender = {"summary": {"fps_target": 30}, "clock": {"t0_perf": 6.0, "wall_minus_perf": 0.0},
              "records": [{"i": i, "in": i / 30, "out": i / 30 + 0.15} for i in range(1900)]}
    for name, d in (("s", sender), ("p", {**player, "counts": {"late": 0, "crc_mismatch": 0}})):
        (tmp_path / f"{name}.json").write_text(json.dumps(d))
    monkeypatch.setattr(sys, "argv", ["x", "--sender", str(tmp_path / "s.json"), "--player", str(tmp_path / "p.json"),
                                      "--out", str(tmp_path / "o.json"), "--network"])
    assert hc.main() == 0
    r = json.loads((tmp_path / "o.json").read_text())
    assert abs(r["end_to_end_s"]["median"] - 0.551) < 1e-6 and abs(r["sent_to_arrival_s"]["median"] - 0.1) < 1e-6
    assert r["network"]["bars"]["delay"] and not r["network"]["valid"]             # no sound in this one
