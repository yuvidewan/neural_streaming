#!/bin/bash
# Gate H2 (docs/PLAN_hybrid.md, amendment 1a): waits for the H1 chain, then calibration,
# integer fine-tuning (1.5 h), the integer development run, the verdict and the web export.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p18_hybrid_phase1
P=C:/hybrid_scratch/pairs
T=C:/hybrid_scratch/h2_int
L=$O/h2.log
until grep -q "H1 chain done" $O/h1_eval.log 2>/dev/null; do sleep 30; done
echo "[$(date '+%m-%d %H:%M')] H2 start" >> $L
$PY -u scripts/hybrid.py calib-int --checkpoint outputs/p17_hybrid_pilot/train/best.pt --pairs $P --out $O/h2_calib.json >> $L 2>&1 || { echo "STOPPED: calib failed" >> $L; exit 1; }
$PY -u scripts/hybrid.py train-int --checkpoint outputs/p17_hybrid_pilot/train/best.pt --calib $O/h2_calib.json --pairs $P --out $T >> $L 2>&1 || { echo "STOPPED: train failed" >> $L; exit 1; }
cp $T/state.json $O/h2_train_state.json
$PY -u scripts/hybrid.py eval-h1 --checkpoint outputs/p17_hybrid_pilot/train/best.pt --int-tables $T/int_tables.npz --map configs/hybrid_sender.json \
  --manifest C:/pilot_scratch/dev/manifest.json --anchors outputs/p16_budget_pilot/anchors.json \
  --streams C:/pilot_scratch/anchor_streams --out C:/hybrid_scratch/h2_results.json >> $L 2>&1 || { echo "STOPPED: eval failed" >> $L; exit 1; }
$PY -u scripts/hybrid.py verdict-h2 --anchors outputs/p16_budget_pilot/anchors.json --results C:/hybrid_scratch/h2_results.json --out $O/h2_verdict.json >> $L 2>&1
$PY -u scripts/hybrid.py export-web --tables $T/int_tables.npz --out web/hybrid/model >> $L 2>&1
echo "[$(date '+%m-%d %H:%M')] H2 chain done" >> $L
