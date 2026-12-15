#!/bin/bash
# Learned quantisation scales on the pilot (docs/PLAN_hybrid.md, the user's decision of
# 2026-12-16): a 2 h integer fine-tune of the float pilot with learned activation scales, the
# held-out check, then (only if it passes) maps and camera scores on all five bases.
# One heavy job at a time. Scores resume from their saved points after a stop.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
T=C:/hybrid_scratch/h2_lsq
E="$PY -u scripts/hybrid_v2_eval.py"
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $L; }
guard() { while true; do powershell.exe -NoProfile -File "$(cygpath -w $O/guard.ps1)" -State "C:\hybrid_scratch\guard.state" >> $L 2>&1; sleep 60; done; }
step() {
  for attempt in 1 2 3; do
    log "$*"
    $E "$@" >> $O/eval.log 2>&1 && return 0
    [ $attempt -lt 3 ] && { log "failed (attempt $attempt): $*; again in 5 min"; sleep 300; }
  done
  log "STOPPED: $*"; exit 1
}
log "learned-scales chain start"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
# the fine-tune has no resume: a failed or stopped attempt starts again from the float pilot
if ! grep -q "integer fine-tuning done" $O/lsq_train.log 2>/dev/null; then
  ok=0
  for attempt in 1 2 3; do
    log "train-int --learn-scales (attempt $attempt)"
    echo "[$(date '+%m-%d %H:%M')] start (attempt $attempt)" >> $O/lsq_train.log
    $PY -u scripts/hybrid.py train-int --checkpoint outputs/p17_hybrid_pilot/train/best.pt \
      --calib outputs/p18_hybrid_phase1/h2_calib.json --pairs C:/hybrid_scratch/pairs --out $T \
      --learn-scales --scale-lr 1e-4 --hours 2 --workers 2 --no-pin >> $O/lsq_train.log 2>&1 && { ok=1; break; }
    log "train-int attempt $attempt failed; again in 5 min"
    sleep 300
  done
  [ $ok = 1 ] || { log "STOPPED: train-int failed 3 times"; exit 1; }
  cp $T/state.json $O/lsq_train_state.json
fi
$E lsq-gate >> $L 2>&1 || { log "STOPPED: learned-scales check not passed (no camera scoring)"; exit 1; }
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  [ -f configs/hybrid_v2_map_pilot_lsq_$b.json ] || step fit-map --model pilot_lsq --base $b
done
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  step score --model pilot_lsq --base $b --set camera1080
done
$E compare-lsq >> $L 2>&1 || { log "STOPPED: compare-lsq"; exit 1; }
log "LSQ CHECK DONE"
