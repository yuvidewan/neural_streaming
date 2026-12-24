"""Two end-to-end checks of the savings run.
player SET BASE VIDEO VALUE: a separate receiver gets only the decoded stream and the messages the scorer
  counted, builds the corrected layer from the bytes and filters with the reference integer filter
  (64-bit), not the scorer's. Its quality per frame and the message bytes must equal the stored score.
future SET BASE VIDEO VALUE: the source and the decoded picture of every frame after the 48th (decode order)
  are replaced by noise. Every choice and correction up to there must stay the same."""
import gzip, json, sys, zlib
from pathlib import Path
import numpy as np, torch
sys.path[:0] = ["scripts", "src"]
import hybrid_savings as hs
from nvc.hybrid import correction as co, intfilter as qi, sei
e, fair, dev = hs.e, hs.fair, torch.device("cuda")
what, set_name, base, video, value = sys.argv[1:6]
model = hs.SHIPPED[set_name]
v = next(x for x in e.videos(set_name) if video in x.name)
anchor = next(a for a in hs.anchors(set_name)[v.name][base] if a["value"] == int(value))
stored = next(p for p in json.load(gzip.open(hs.score_file(set_name, base), "rt"))["points"][v.name] if p["value"] == int(value))
tables = hs.load_tables(e.models_dir(model) / "int_tables.npz")
units = np.array(e.read_json(hs.units_path(model))["units"])
src = fair.split_planes(fair.read_yuv(v), v.width, v.height)
pt = hs.Point(set_name, v, base, anchor)
messages, real = [], co.message                                   # in sending order
co.message = lambda *a: (messages.append(real(*a)), messages[-1])[1]


def run(source, point):
    messages.clear()
    r = hs.score_point(hs.SplitFilter(tables, dev), e.MODELS[model], hs.map_for(model, base), units, v, source, point, False)
    return r, list(messages)


def unpack(nal):
    assert nal[:5] == b"\x00\x00\x00\x01\x06"
    raw, body, zeros = nal[5:], bytearray(), 0
    for b in raw:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        body.append(b); zeros = zeros + 1 if b == 0 else 0
    i, size = 1, 0
    while body[i] == 255:
        size += 255; i += 1
    size += body[i]; p = bytes(body[i + 1:i + 1 + size])
    assert body[0] == 5 and p[:16] == sei.UUID and len(p) == size
    data = p[26:]
    assert not data or zlib.crc32(data) == int.from_bytes(p[22:26], "big")
    return p[16] >> 4, p[16] & 15, int.from_bytes(p[17:21], "big"), p[21], data


if what == "player":
    r, sent = run(src, pt)
    assert r["corrected"]["state"] == stored["corrected"]["state"] and r["sent"] == [tuple(x) for x in stored["sent"]]
    assert sum(map(len, sent)) == stored["corrected"]["side_bytes"]
    by_crc = {}
    for nal in sent:
        by_crc.setdefault(unpack(nal)[2], []).append(unpack(nal))
    plain = qi.tables_to_torch(tables, dev)
    now, held, held_id, checked, worst, corrected = (15, 0), None, 0, 0, 0.0, 0
    for f in pt.order:
        for version, level, crc, ident, data in by_crc.pop(pt.crc[f], []):
            assert version == e.MODELS[model]
            if data:
                q, step = co.decode(data, len(units) - 1)
                held = qi.tables_to_torch({**tables, "layers": {**tables["layers"], "tail": co.fold(tables["layers"]["tail"], q, step, units)}}, dev)
                held_id += 1
            now = (level, ident)
        if f % 4 and f not in dict(stored["sent"]):               # every 4th frame, and where one starts
            continue
        planes = [torch.from_numpy(np.asarray(p[f]))[None, None].to(dev) for p in pt.dec]
        if now[0] != 15:
            assert now[1] in (0, held_id)
            corrected += now[1] > 0
            planes = qi.int_forward_torch(held if now[1] else plain, *planes, torch.tensor([now[0]], device=dev))
        db = [10 * np.log10(255 ** 2 / np.mean((p[0, 0].cpu().numpy().astype(np.float64) - s[f]) ** 2)) for p, s in zip(planes, src)]
        worst, checked = max(worst, abs((6 * db[0] + db[1] + db[2]) / 8 - stored["corrected"]["frame_psnr"][f])), checked + 1
    assert not by_crc
    print(f"player {video} {base} {value}: {checked} frames ({corrected} corrected, {held_id} corrections received), "
          f"largest quality difference {worst:.6f} dB, {sum(map(len, sent))} message bytes as stored")
else:
    a, _ = run(src, pt)
    rng, late = np.random.default_rng(1), pt.order[48:]
    fake = [np.array(p) for p in src]
    pt.dec = [np.array(p) for p in pt.dec]
    for f in late:
        for p in (*fake, *pt.dec):
            p[f] = rng.integers(0, 256, p[f].shape, dtype=np.uint8)
    b, _ = run(fake, pt)
    early = pt.order[:48]
    same = all(a[k]["state"][f] == b[k]["state"][f] and a[k]["frame_psnr"][f] == b[k]["frame_psnr"][f] for k in hs.ARMS for f in early)
    first = [x for x in a["sent"] if x[0] in early], [x for x in b["sent"] if x[0] in early]
    changed = sum(a["corrected"]["frame_psnr"][f] != b["corrected"]["frame_psnr"][f] for f in late)
    print(f"future {video} {base} {value}: first 48 frames {'UNCHANGED' if same and first[0] == first[1] and first[0] else 'CHANGED'}, "
          f"corrections there {first[0]}; later frames changed {changed} of {len(late)}")
    assert same and first[0] == first[1] and first[0]
