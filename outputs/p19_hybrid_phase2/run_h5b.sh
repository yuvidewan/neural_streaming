#!/bin/bash
# The new order (user's decision of 2026-12-21, after the pilot was found to have the same
# calibration flaw as the temporal run): (1) the pilot's gate-H2 fine-tune again, same recipe and
# hours, calibrated with the last stream point by its positive part, then its camera score on
# x264 low-delay against the shipped pilot; (2) spatial v2 with the fix (full_fix) finishes its
# 12 h and gets every H5 score; (3) gate H5, bars unchanged: the temporal filter's main bar first
# (x264 low-delay camera); missed, H5 has failed and its other bars are not scored; met, they are.
# One heavy GPU job at a time; every step resumes after a stop (the pilot fine-tune starts again).
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
T=$O/train.log
F=C:/hybrid_scratch/h2_fix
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
log "H5 chain start (pilot fix, then full_fix, then H5's main bar; decision of 2026-12-21)"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

# (1) the pilot with the calibration fix: gate H2's recipe (its calibration file and quantile,
# 1.5 h, lr 5e-5) with --last-positive. No resume: a failed or stopped attempt starts again.
if ! grep -q "integer fine-tuning done" $O/pilot_fix_train.log 2>/dev/null; then
  ok=0
  for attempt in 1 2 3; do
    log "train-int --last-positive (attempt $attempt)"
    echo "[$(date '+%m-%d %H:%M')] start (attempt $attempt)" >> $O/pilot_fix_train.log
    $PY -u scripts/hybrid.py train-int --checkpoint outputs/p17_hybrid_pilot/train/best.pt \
      --calib outputs/p18_hybrid_phase1/h2_calib.json --pairs C:/hybrid_scratch/pairs --out $F \
      --last-positive --workers 2 --no-pin >> $O/pilot_fix_train.log 2>&1 && { ok=1; break; }
    log "train-int attempt $attempt failed; again in 5 min"
    sleep 300
  done
  [ $ok = 1 ] || { log "STOPPED: train-int --last-positive failed 3 times"; exit 1; }
  cp $F/state.json $O/pilot_fix_train_state.json
fi
$E fix-check >> $L 2>&1 || { log "STOPPED: the pilot-fix tables are not exact"; exit 1; }
[ -f configs/hybrid_v2_map_pilot_fix_x264_lowdelay.json ] || step fit-map --model pilot_fix --base x264_lowdelay
step score --model pilot_fix --base x264_lowdelay --set camera1080
$E compare-fix >> $L 2>&1 || { log "STOPPED: compare-fix"; exit 1; }
log "PILOT FIX DONE"

# (2) spatial v2 with the fix: the rest of its 12 h, then every score H5 compares
train full_fix
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
  [ -f configs/hybrid_v2_map_full_fix_$b.json ] || step fit-map --model full_fix --base $b
done
step score --model full_fix --base x264_lowdelay --set camera1080 --full
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency; do step score --model full_fix --base $b --set camera1080; done
for s in screen anim; do for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
  step score --model full_fix --base $b --set $s
done; done
log "FULL_FIX SCORED"

# (3) gate H5: the main bar first
[ -f configs/hybrid_v2_map_temporal_x264_lowdelay.json ] || step fit-map --model temporal --base x264_lowdelay
step score --model temporal --base x264_lowdelay --set camera1080 --full
$E h5-main >> $L 2>&1
rc=$?
case $rc in
  0)
    log "H5 main bar met: scoring the other bars"
    for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
      [ -f configs/hybrid_v2_map_temporal_$b.json ] || step fit-map --model temporal --base $b
    done
    for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency; do step score --model temporal --base $b --set camera1080; done
    for s in screen anim; do for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
      step score --model temporal --base $b --set $s
    done; done
    $E verdict-h5 >> $L 2>&1 || { log "STOPPED: verdict-h5"; exit 1; } ;;
  3) log "H5 main bar missed: gate H5 failed, its other bars not scored" ;;
  *) log "STOPPED: h5-main"; exit 1 ;;
esac
log "H5 DONE"
log "H5 CHAIN DONE"
