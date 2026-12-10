#!/bin/bash
# Phase 2 training, one run at a time (amendments 1b, 1b-2): full (12 h), light (8 h),
# temporal (12 h), full upscaler (12 h), light upscaler (8 h). Each run resumes after a stop.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/train.log
latest() { N=$(grep -n "pairs start" $O/pairs.log | tail -1 | cut -d: -f1); tail -n +${N:-1} $O/pairs.log; }
until latest | grep -q "PAIRS DONE\|STOPPED"; do sleep 60; done
latest | grep -q "PAIRS DONE" || { echo "STOPPED: pairs not built" >> $L; exit 1; }
for m in full light temporal up_full up_light; do
  if grep -q "\"done\": true" C:/hybrid_scratch/v2_$m/state.json 2>/dev/null; then continue; fi
  ok=0
  for attempt in 1 2 3 4 5; do
    echo "[$(date '+%m-%d %H:%M')] train $m start (attempt $attempt)" >> $L
    if $PY -u scripts/hybrid_v2_train.py --model $m --out C:/hybrid_scratch/v2_$m >> $L 2>&1; then ok=1; break; fi
    echo "[$(date '+%m-%d %H:%M')] train $m attempt $attempt failed; resuming from its last save in 5 min" >> $L
    sleep 300
  done
  [ $ok = 1 ] || { echo "STOPPED: train $m failed 5 times" >> $L; exit 1; }
  cp C:/hybrid_scratch/v2_$m/state.json $O/train_${m}_state.json
done
echo "[$(date '+%m-%d %H:%M')] TRAIN ALL DONE" >> $L
