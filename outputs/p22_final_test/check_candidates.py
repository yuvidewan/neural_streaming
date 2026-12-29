"""The clips that the overlap check listed "for the user": are their frames in the pictures our filters really learned from?

The hybrid filters learned from Vimeo-90K chunks 4 and 5 only (besides DAVIS, screen and Cosmos frames). Those source frames are
stored in the pilot's training pairs, so the rule of scripts/fetch_final_clips.py for "the other frame is on this laptop" applies:
hash within 6 bits, then correlation of the 160x90 luma pictures at 0.9 or more. Every one of the 7 frames of a clip is
hashed when its first or last frame comes within 14 bits of a test frame. No picture is shown or saved.

    python outputs/p22_final_test/check_candidates.py
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "outputs" / "p12_audit2")]
import fetch_final_clips as fc, fetch_final_originals as fo  # noqa: E401,E402
from c1_leakage import phash  # noqa: E402

CLIPS = [("films", "sintel_trailer"), ("mcljcv", "videoSRC06"), ("mcljcv", "videoSRC08"), ("xiph", "blue_sky")]
PAIRS = Path("C:/hybrid_scratch/pairs")


def frame(fh, record, f):
    w, h = record["width"], record["height"]
    fh.seek(record["offset"] + f * w * h * 3 // 2)
    return Image.fromarray(np.frombuffer(fh.read(w * h), np.uint8).reshape(h, w))


def main():
    began, test = time.time(), []
    for g, n in CLIPS:
        p = fo.path_of(g, n)
        head = len(p.open("rb").readline(200))
        test += [(n, i, fc.luma(p, fo.W, fo.H, i, head, 6)) for i in range(96)]
    with ThreadPoolExecutor(4) as pool:
        t = np.array(list(pool.map(lambda x: phash(x[2]), test)), dtype=np.uint64)
    result = {n: {"candidates": 0, "best_correlation": 0.0, "matches": 0, "clips": []} for _, n in CLIPS}
    seen = 0
    for name in ("vimeo4", "vimeo5"):
        records = json.loads((PAIRS / f"{name}.json").read_text(encoding="utf-8"))["records"]

        def ends(part):
            with (PAIRS / f"{name}.bin").open("rb") as fh:
                return [(r, [phash(frame(fh, r, f)) for f in (0, r["frames"] - 1)]) for r in part]
        with ThreadPoolExecutor(4) as pool:
            hashed = [x for part in pool.map(ends, [records[i::4] for i in range(4)]) for x in part]
        seen += len(hashed)
        with (PAIRS / f"{name}.bin").open("rb") as fh:
            for r, two in hashed:
                if np.bitwise_count(np.array(two, dtype=np.uint64)[:, None] ^ t[None]).min() > 14:
                    continue
                for f in range(r["frames"]):
                    picture = frame(fh, r, f)
                    d = np.bitwise_count(np.uint64(phash(picture)) ^ t)
                    for j in np.nonzero(d <= fc.THRESHOLD)[0]:
                        n, i, own = test[j]
                        c = fc.correlation(fc.small(own), fc.small(picture))
                        x = result[n]
                        x["candidates"] += 1
                        x["best_correlation"] = max(x["best_correlation"], round(c, 4))
                        x["matches"] += c >= fc.CORRELATION
                        if f"{name}/{r['clip']}" not in x["clips"]:
                            x["clips"].append(f"{name}/{r['clip']}")
    out = {"training_clips": seen, "rule": "6 bits, then correlation 0.9", "clips": result}
    (fc.OUT / "candidates.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{seen} training clips, {time.time() - began:.0f} s")
    for n, x in result.items():
        print(f"{n:16} {x['candidates']} candidates, best correlation {x['best_correlation']}, {x['matches']} matches, training clips {x['clips'][:8]}")


main()
