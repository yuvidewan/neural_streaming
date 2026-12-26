#!/bin/bash
# The light filter once more (docs/PLAN_more_savings.md, step 3), after trials A, B and C: 8 h with full_fix's
# recipe, then light_fix against light v2 at 720p and 480p: x264 low-delay first; the other four base encoders
# only if it is at least 0.5 points better there. Waits for run_bc.sh to end; light-start then says which loss
# the run gets (trial C's, unless C was worse than pilot_fix on the camera videos). One heavy job at a time;
# everything goes on where it stopped when started again. Bars: scripts/hybrid_step3.py.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
O=outputs/p21_more_savings/step3
D=C:/hybrid_scratch/v2_light_fix
S="$PY -u scripts/hybrid_step3.py"
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/light.log; }
step() {
  name=$1; shift
  for attempt in 1 2 3; do
    log "$name (attempt $attempt)"
    "$@" >> $O/$name.log 2>&1; code=$?
    [ $code = 0 ] && return 0
    [ $code = 3 ] && { log "LIGHT RUN DONE: $name, bar missed"; exit 0; }
    [ $attempt -lt 3 ] && { log "$name failed with $code; again in 5 min"; sleep 300; }
  done
  log "STOPPED: $name failed 3 times"; exit 1
}
# frees the chain from a run that hangs on exit after a GPU error (p19_hybrid_phase2/guard.ps1)
guard() { while true; do powershell.exe -NoProfile -File "$(cygpath -w outputs/p19_hybrid_phase2/guard.ps1)" -State "C:\hybrid_scratch\guard.state" >> $O/light.log 2>&1; sleep 60; done; }
log "light filter queued"
until tail -1 $O/step3.log | grep -q "STEP 3 QUEUE DONE"; do
  tail -1 $O/step3.log | grep -q "STOPPED" && { log "STOPPED: run_bc.sh stopped, the light filter was not started"; exit 1; }
  sleep 20
done
[ -f $O/light_start.json ] || $S light-start >> $O/light_start.log 2>&1
LOSS=$(sed -n 's/.*"loss": "\([a-z]*\)".*/\1/p' $O/light_start.json 2>/dev/null)
[ -n "$LOSS" ] || { log "STOPPED: light-start failed"; exit 1; }
log "loss: $LOSS"
sleep 10
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
for attempt in $(seq 1 20); do
  grep -q '"done": true' $D/state.json 2>/dev/null && break
  log "train light_fix (attempt $attempt)"
  $PY -u scripts/hybrid_v2_train.py --model light_fix --loss $LOSS --out $D >> $O/light_train.log 2>&1 && break
  log "train light_fix failed; resuming in 5 min"
  sleep 300
done
grep -q '"done": true' $D/state.json || { log "STOPPED: train light_fix failed 20 times"; exit 1; }
[ -f $O/light_gate.json ] || step light_gate $S light-gate
map() { [ -f configs/hybrid_v2_map_light_fix_$1.json ] || step light_map_$1 $PY -u scripts/hybrid_v2_eval.py fit-map --model light_fix --base $1; }
map x264_lowdelay
[ -f configs/hybrid_correction_light_fix.json ] || step light_units $PY -u scripts/hybrid_savings.py units --model light_fix
step light_score_x264_lowdelay $S light-score x264_lowdelay
step light_verdict $S light-verdict
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  map $b
  step light_score_$b $S light-score $b
done
step light_verdict $S light-verdict
log "LIGHT RUN DONE"
