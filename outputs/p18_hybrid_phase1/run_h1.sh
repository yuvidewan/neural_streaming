#!/bin/bash
# Gate H1 on the development streams (docs/PLAN_hybrid.md, amendment 1a), then the speed check.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p18_hybrid_phase1
$PY -u scripts/hybrid.py eval-h1 --checkpoint outputs/p17_hybrid_pilot/train/best.pt --map configs/hybrid_sender.json \
  --manifest C:/pilot_scratch/dev/manifest.json --anchors outputs/p16_budget_pilot/anchors.json \
  --streams C:/pilot_scratch/anchor_streams --out C:/hybrid_scratch/h1_results.json >> $O/h1_eval.log 2>&1 || { echo "eval failed" >> $O/h1_eval.log; exit 1; }
$PY -u scripts/hybrid.py verdict-h1 --anchors outputs/p16_budget_pilot/anchors.json --results C:/hybrid_scratch/h1_results.json --out $O/h1_verdict.json >> $O/h1_eval.log 2>&1
$PY -u scripts/hybrid.py speed-h1 --checkpoint outputs/p17_hybrid_pilot/train/best.pt --out $O/h1_speed.json >> $O/h1_eval.log 2>&1
echo "H1 chain done" >> $O/h1_eval.log
