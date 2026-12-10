#!/bin/bash
# Amendment 1b: the fixed Cosmos Laundromat subset (user approved the download on 2026-12-10).
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
.venv/Scripts/python.exe -u scripts/fetch_cosmos.py --out C:/hybrid_scratch/cosmos_png \
  --list outputs/p19_hybrid_phase2/cosmos_frames.json --workers 4 >> C:/hybrid_scratch/cosmos_fetch.log 2>&1 \
  && echo "FETCH DONE" >> C:/hybrid_scratch/cosmos_fetch.log || echo "FETCH STOPPED" >> C:/hybrid_scratch/cosmos_fetch.log
