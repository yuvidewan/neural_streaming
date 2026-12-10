#!/bin/bash
# Phase 2: full v2 (12 GPU h) then light v2 (8 GPU h), after every pair set is built.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/train.log
until grep -q "PAIRS DONE\|STOPPED" $O/pairs.log; do sleep 60; done
grep -q "PAIRS DONE" $O/pairs.log || { echo "STOPPED: pairs not built" >> $L; exit 1; }
for m in full light; do
  echo "[$(date '+%m-%d %H:%M')] train $m start" >> $L
  $PY -u scripts/hybrid_v2_train.py --model $m --out C:/hybrid_scratch/v2_$m >> $L 2>&1 || { echo "STOPPED: train $m failed" >> $L; exit 1; }
  cp C:/hybrid_scratch/v2_$m/state.json $O/train_${m}_state.json
done
echo "[$(date '+%m-%d %H:%M')] TRAIN FL DONE" >> $L
