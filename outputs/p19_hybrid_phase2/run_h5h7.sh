#!/bin/bash
# Gates H7 and H5 in the background (decision of 2026-12-16, 23:30), one heavy GPU job at a time:
# full upscaler training, H7, temporal training, H5. Every step resumes after a stop; a training
# run that fails is restarted from its last save.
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
log "H5/H7 chain start"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

# gate H7 (amendment 1b-2; the light upscaler only if H7 passes)
train up_full
for b in x264_lowdelay nvenc_lowlatency; do
  [ -f configs/hybrid_v2_map_up_full_$b.json ] || step fit-map --model up_full --base $b
done
for sb in "camera1080 x264_lowdelay" "screen x264_lowdelay" "anim x264_lowdelay" "camera1080 nvenc_lowlatency"; do
  set -- $sb
  step h7 --set $1 --base $2
done
$E verdict-h7 >> $L 2>&1
log "H7 DONE"

# gate H5
train temporal
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
  [ -f configs/hybrid_v2_map_temporal_$b.json ] || step fit-map --model temporal --base $b
done
step score --model temporal --base x264_lowdelay --set camera1080 --full
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency; do step score --model temporal --base $b --set camera1080; done
for s in screen anim; do for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
  step score --model temporal --base $b --set $s
done; done
$E verdict-h5 >> $L 2>&1
log "H5 DONE"
log "H5/H7 CHAIN DONE"
