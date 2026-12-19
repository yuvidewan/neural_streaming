#!/bin/bash
# Gate H5 again (user's decision of 2026-12-19, 20:40, "both from the start"): the temporal filter,
# continued from the 0.75 h test of the calibration fix, and spatial v2 trained again with the same
# fix (full_fix), then the maps and scores of both, then the verdict against full_fix (bars
# unchanged). One heavy GPU job at a time; every step resumes after a stop.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
T=$O/train.log
E="$PY -u scripts/hybrid_v2_eval.py"
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $L; }
# every minute: free the chain from a run stuck on exit after a GPU error (guard.ps1)
guard() { while true; do powershell.exe -NoProfile -File "$(cygpath -w $O/guard.ps1)" -State "C:\hybrid_scratch\guard.state" >> $L 2>&1; sleep 60; done; }
train() {
  m=$1
  grep -q "\"done\": true" C:/hybrid_scratch/v2_$m/state.json 2>/dev/null && return 0
  for attempt in $(seq 1 20); do
    log "train $m (attempt $attempt)"
    echo "[$(date '+%m-%d %H:%M')] train $m start (attempt $attempt)" >> $T
    $PY -u scripts/hybrid_v2_train.py --model $m --out C:/hybrid_scratch/v2_$m >> $T 2>&1 && { cp C:/hybrid_scratch/v2_$m/state.json $O/train_${m}_state.json; return 0; }
    log "train $m attempt $attempt failed; resuming in 5 min"
    sleep 300
  done
  log "STOPPED: train $m failed 20 times"; exit 1
}
# eval steps resume where they stopped, so a failed one is tried again (three times in all)
step() {
  for attempt in 1 2 3; do
    log "$*"
    $E "$@" >> $O/eval.log 2>&1 && return 0
    [ $attempt -lt 3 ] && { log "failed (attempt $attempt): $*; again in 5 min"; sleep 300; }
  done
  log "STOPPED: $*"; exit 1
}
log "H5 chain start (temporal + full_fix)"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

train temporal
train full_fix
for m in temporal full_fix; do
  for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
    [ -f configs/hybrid_v2_map_${m}_$b.json ] || step fit-map --model $m --base $b
  done
  step score --model $m --base x264_lowdelay --set camera1080 --full
  for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency; do step score --model $m --base $b --set camera1080; done
  for s in screen anim; do for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
    step score --model $m --base $b --set $s
  done; done
done
$E verdict-h5 >> $L 2>&1
log "H5 DONE"
log "H5 CHAIN DONE"
