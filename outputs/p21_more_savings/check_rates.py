"""Second look at the savings run, without the project's BD-rate code: rates from the files on disk,
a plain area between straight-line curves (numpy only); plus what it would cost to send the
correction in force again at every key frame (for people who join or seek there)."""
import gzip, json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["scripts", "src"]
import hybrid_savings as hs
e, fair = hs.e, hs.fair
OUT = Path("outputs/p21_more_savings")


def area(a, b):
    """Mean log-rate difference over the shared quality range, straight lines, 4000 steps."""
    (ra, qa), (rb, qb) = (np.array(sorted(x, key=lambda p: p[1])).T for x in (a, b))
    q = np.linspace(max(qa[0], qb[0]), min(qa[-1], qb[-1]), 4001)
    d = np.interp(q, qb, np.log(rb)) - np.interp(q, qa, np.log(ra))
    return 100 * (np.exp(np.trapezoid(d, q) / (q[-1] - q[0])) - 1)


verdict = json.load(open(OUT / "verdict.json"))["results"]
worst, rows = 0, []
for key, res in verdict.items():
    set_name, base = key.split("/")
    if base == hs.VISUAL:
        continue
    data = json.load(gzip.open(hs.score_file(set_name, base), "rt")) if str(hs.score_file(set_name, base)).endswith("gz") else json.load(open(hs.score_file(set_name, base)))
    A = hs.anchors(set_name)
    mean = {k: [] for k in ("today", "sticky", "corrected", "again")}
    pch = {k: [] for k in mean}
    for v in e.videos(set_name):
        pts = data["points"][v.name]
        assert [p["value"] for p in pts] == list(e.POINTS)
        px = v.width * v.height * v.frames / 8
        size = {p["value"]: e.stream_path(set_name, v.name, base, p["value"]).stat().st_size for p in pts}
        plain = [(size[a["value"]] / px, a["psnr_yuv"]) for a in A[v.name][base]]
        curves = {k: [((size[p["value"]] + p[k]["side_bytes"]) / px, p[k]["psnr_yuv"]) for p in pts] for k in hs.ARMS}
        curves["again"] = []
        for p in pts:
            keys = [f for f in range(30, v.frames, 30)] if base != "x264_default" else []
            extra = 0
            for f in keys:                       # low-delay bases: decode order = display order
                got = [n for g, n in p["sent"] if g <= f]
                if got and not any(g == f for g, _ in p["sent"]):
                    extra += got[-1] + 5         # the bytes again, their CRC-32, a longer size field
            curves["again"].append(((size[p["value"]] + p["corrected"]["side_bytes"] + extra) / px, p["corrected"]["psnr_yuv"]))
        for k, c in curves.items():
            mean[k].append(area(plain, c))
            pch[k].append(fair.compare(plain, c)["bd_rate"])
    for k in hs.ARMS:
        worst = max(worst, max(abs(x - res["per_video"][k][v.name]) for x, v in zip(pch[k], e.videos(set_name))))
    print(f"{key:36} straight lines: " + "  ".join(f"{k} {np.mean(x):+6.2f}" for k, x in mean.items() if k != "again")
          + f"   | project's: corrected {np.mean(pch['corrected']):+6.2f}, sent again at key frames {np.mean(pch['again']):+6.2f}")
print(f"largest difference between the verdict and rates recomputed from the files: {worst:.2e} points")
