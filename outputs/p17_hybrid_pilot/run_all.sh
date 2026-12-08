#!/usr/bin/env bash
# docs/PLAN_hybrid_pilot.md, the whole chain, one heavy job at a time. Every step resumes.
# Downloads (approved by the user on 2026-12-09): Vimeo-90K chunks 4 and 5 from Kaggle
# (wangsally/vimeo-90k-4 and -5, about 8.70 and 8.86 GiB), one at a time, each deleted once its
# pairs are written. The development videos and the x264 streams come from the budget pilot.
cd "$(dirname "$0")/../.."
set -uo pipefail
export PYTHONIOENCODING=utf-8
export PATH="$PWD/.venv/Scripts:$PATH"   # kaggle CLI lives in the venv
O=outputs/p17_hybrid_pilot
B=outputs/p16_budget_pilot
PY=.venv/Scripts/python.exe
S=C:/hybrid_scratch
P=$S/pairs
M=C:/pilot_scratch/dev/manifest.json
T=$O/train
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/chain.log; }
stop() { log "STOPPED: $*"; exit 1; }
mkdir -p $O $P

# 1. The budget test (and the rest of the pilot's tests) must pass before anything counts.
$PY -m pytest -q tests/test_hybrid_filter.py >> $O/tests.log 2>&1 || stop "TESTS FAILED"
$PY -u scripts/hybrid_pilot.py macs --out $O/macs.json >> $O/tests.log 2>&1
log "tests and budget passed"

# 2. Training pairs: DAVIS (on disk), then Vimeo chunks 4 and 5.
$PY -u scripts/hybrid_pilot.py pairs-davis --pairs $P >> $O/pairs.log 2>&1 || stop "DAVIS pairs failed"
for K in 4 5; do
  $PY -u scripts/hybrid_pilot.py pairs-vimeo --chunk $K --pairs $P --scratch-dir $S/vimeo >> $O/pairs.log 2>&1 \
    || stop "Vimeo chunk $K pairs failed (rerun resumes)"
  log "vimeo chunk $K pairs done (chunk deleted)"
done

# 3. Training: configs/hybrid_pilot.json, at most 24 GPU hours; best.pt is chosen on held-out clips.
if [ ! -f $T/model.pt ]; then
  $PY -u scripts/hybrid_pilot.py train --pairs $P --out $T >> $O/train.log 2>&1 \
    || stop "training failed (it resumes from $T/latest.pt on a rerun)"
fi
log "training done"

# 4. Evaluation on the development set, the verdict, speed.
$PY -u scripts/hybrid_pilot.py eval --checkpoint $T/best.pt --manifest $M --anchors $B/anchors.json \
    --streams C:/pilot_scratch/anchor_streams --out $O/hybrid.json >> $O/eval.log 2>&1 || stop "eval failed"
$PY -u scripts/hybrid_pilot.py verdict --checkpoint $T/best.pt --anchors $B/anchors.json \
    --results $O/hybrid.json --out $O/verdict.json >> $O/eval.log 2>&1 || stop "verdict failed"
$PY -u scripts/hybrid_pilot.py speed --checkpoint $T/best.pt --out $O/speed.json >> $O/eval.log 2>&1
log "$(head -1 $O/verdict.txt)"
log "done"
