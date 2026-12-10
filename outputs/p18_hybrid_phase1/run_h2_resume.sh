#!/bin/bash
# Gate H2, resumed after the user's stop at 00:21 on 2026-12-10: the tail of run_h2.sh
# (calibration and integer fine-tuning had finished), then the bit-exact check of
# run_h2_verify.sh. eval-h1 skips the points already saved in h2_results.json.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p18_hybrid_phase1
T=C:/hybrid_scratch/h2_int
L=$O/h2.log
echo "[$(date '+%m-%d %H:%M')] H2 start (resumed: dev run, verdict, export)" >> $L
cp $T/state.json $O/h2_train_state.json
$PY -u scripts/hybrid.py eval-h1 --checkpoint outputs/p17_hybrid_pilot/train/best.pt --int-tables $T/int_tables.npz --map configs/hybrid_sender.json \
  --manifest C:/pilot_scratch/dev/manifest.json --anchors outputs/p16_budget_pilot/anchors.json \
  --streams C:/pilot_scratch/anchor_streams --out C:/hybrid_scratch/h2_results.json >> $L 2>&1 || { echo "STOPPED: eval failed" >> $L; exit 1; }
$PY -u scripts/hybrid.py verdict-h2 --anchors outputs/p16_budget_pilot/anchors.json --results C:/hybrid_scratch/h2_results.json --out $O/h2_verdict.json >> $L 2>&1
$PY -u scripts/hybrid.py export-web --tables $T/int_tables.npz --out web/hybrid/model >> $L 2>&1
echo "[$(date '+%m-%d %H:%M')] H2 chain done" >> $L
V=$O/h2_verify.log
echo "[$(date '+%m-%d %H:%M')] verify start" >> $V
$PY -u scripts/hybrid.py verify-web --results $O/web_h2_verify_all.json --tables $T/int_tables.npz \
  --streams C:/hybrid_scratch/web/dev_streams --out $O/h2_bitexact.json --device cuda >> $V 2>&1 || { echo "STOPPED: verify failed" >> $V; exit 1; }
echo "[$(date '+%m-%d %H:%M')] verify done" >> $V
