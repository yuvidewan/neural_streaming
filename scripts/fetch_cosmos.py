"""Download the fixed Cosmos Laundromat subset of docs/PLAN_hybrid.md, amendment 1b.

Source: the lossless 8-bit PNG frames on media.xiph.org (2048x858, 24 frames/s, 18,191 frames;
Blender Foundation, CC BY-SA 4.0). The subset is fixed by rule, not picked by looking:
- 44 training segments of 32 frames, evenly spaced over frames 240 to 14,399;
- a segment is skipped if any of its frames is under 200 KB in the server's listing
  (titles, black, credits);
- two development clips of 96 frames start at frames 4,320 and 10,080, and training segments
  within 480 frames of them are dropped.
Every file is checked against the server's SHA256SUMS.txt. Files already present and correct
are kept, so the script resumes after a stop.

    python scripts/fetch_cosmos.py --out C:/hybrid_scratch/cosmos_png --list outputs/p19_hybrid_phase2/cosmos_frames.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://media.xiph.org/cosmoslaundromat/Cosmos_Laundromat_1-2k-png/"
FIRST, LAST = 240, 14_399
SEGMENTS, SEG_LEN = 44, 32
MIN_BYTES = 200_000
DEV_STARTS, DEV_LEN, DEV_GAP = (4_320, 10_080), 96, 480
AGENT = {"User-Agent": "research-dataset-fetch/1.0"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r:
        return r.read()


def listing_sizes(html: str) -> dict[int, int]:
    """frame number -> size in bytes from the Apache index (K and M are powers of 1024)."""
    sizes = {}
    for name, size in re.findall(r'href="(\d{5})\.png".*?<td align="right">[^<]*</td>'
                                 r'<td align="right">\s*([\d.]+[KMG]?)\s*</td>', html):
        mult = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}.get(size[-1], 1)
        sizes[int(name)] = int(float(size.rstrip("KMG")) * mult)
    return sizes


def select(sizes: dict[int, int]) -> dict[str, list[list[int]]]:
    dev = [list(range(s, s + DEV_LEN)) for s in DEV_STARTS]
    train, skipped = [], []
    for i in range(SEGMENTS):
        start = FIRST + round(i * (LAST + 1 - SEG_LEN - FIRST) / (SEGMENTS - 1))
        frames = list(range(start, start + SEG_LEN))
        near_dev = any(frames[0] <= d[-1] + DEV_GAP and frames[-1] >= d[0] - DEV_GAP for d in dev)
        small = any(sizes.get(f, 0) < MIN_BYTES for f in frames)
        (skipped if near_dev or small else train).append(frames)
    return {"train": train, "dev": dev, "skipped": skipped}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sizes = listing_sizes(get(BASE).decode("utf-8", "replace"))
    sums = {}
    for line in get(BASE + "SHA256SUMS.txt").decode().splitlines():
        parts = line.split()
        if len(parts) == 2:
            sums[parts[1].lstrip("*").split("/")[-1]] = parts[0].lower()
    chosen = select(sizes)
    frames = sorted({f for group in chosen["train"] + chosen["dev"] for f in group})
    args.list.parent.mkdir(parents=True, exist_ok=True)
    args.list.write_text(json.dumps({
        "source": BASE, "licence": "CC BY-SA 4.0, Blender Foundation | gooseberry.blender.org",
        "listed_frames": len(sizes), "train_segments": chosen["train"], "dev_clips": chosen["dev"],
        "skipped_segments": chosen["skipped"], "frames": len(frames),
        "listed_bytes": sum(sizes.get(f, 0) for f in frames)}, indent=1), encoding="utf-8")
    print(f"{len(chosen['train'])} training segments, {len(chosen['skipped'])} skipped, "
          f"{len(frames)} frames, about {sum(sizes.get(f, 0) for f in frames) / 1e9:.2f} GB", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    def fetch(f: int) -> None:
        name = f"{f:05d}.png"
        path = args.out / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sums[name]:
            return
        data = get(BASE + name)
        if hashlib.sha256(data).hexdigest() != sums[name]:
            raise SystemExit(f"{name}: SHA-256 does not match the server's list")
        path.write_bytes(data)

    # the server gives each connection about 0.24 MB/s; 4 connections stay polite
    with ThreadPoolExecutor(args.workers) as pool:
        for n, _ in enumerate(pool.map(fetch, frames)):
            if n % 100 == 0:
                print(f"  {n}/{len(frames)}", flush=True)
    print("done: every frame matches SHA256SUMS.txt", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
