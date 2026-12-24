#!/bin/bash
# Step 3 of docs/PLAN_more_savings.md, trial A: the float pilot fine-tuned as an integer filter for 2 h,
# calibrated with the fix and with learned scales. No resume: a failed or stopped attempt starts again.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
O=outputs/p21_more_savings/step3
T=C:/hybrid_scratch/s3_a
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/step3.log; }
log "trial A start"
for attempt in 1 2 3; do
  echo "[$(date '+%m-%d %H:%M')] start (attempt $attempt)" >> $O/a_train.log
  $PY -u scripts/hybrid.py train-int --checkpoint outputs/p17_hybrid_pilot/train/best.pt \
    --calib outputs/p18_hybrid_phase1/h2_calib.json --pairs C:/hybrid_scratch/pairs --out $T \
    --last-positive --learn-scales --scale-lr 1e-4 --hours 2 --workers 2 --no-pin >> $O/a_train.log 2>&1 && { log "trial A trained"; exit 0; }
  log "trial A attempt $attempt failed; again in 5 min"
  sleep 300
done
log "STOPPED: trial A failed 3 times"; exit 1
