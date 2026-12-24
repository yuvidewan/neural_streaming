#!/bin/bash
# Step 3 of docs/PLAN_more_savings.md, after trial A: its bar, trials B and C (2 h each) and their bars, then
# the best trial that passed against pilot_fix on the camera videos: x264 low-delay first; the other four
# base encoders only if it is at least 0.3 points better there. One heavy job at a time. Everything goes on
# where it stopped when started again. Bars: scripts/hybrid_step3.py.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
O=outputs/p21_more_savings/step3
S="$PY -u scripts/hybrid_step3.py"
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/step3.log; }
# step NAME COMMAND...: three attempts; exit code 3 means a bar was missed, which ends the queue without an error
step() {
  name=$1; shift
  for attempt in 1 2 3; do
    log "$name (attempt $attempt)"
    "$@" >> $O/$name.log 2>&1; code=$?
    [ $code = 0 ] && return 0
    [ $code = 3 ] && { log "STEP 3 QUEUE DONE: $name, bar missed"; exit 0; }
    [ $attempt -lt 3 ] && { log "$name failed with $code; again in 5 min"; sleep 300; }
  done
  log "STOPPED: $name failed 3 times"; exit 1
}
log "queue for B and C start"
until grep -q "integer fine-tuning done" $O/a_train.log; do
  tail -1 $O/step3.log | grep -q "STOPPED" && exit 1
  sleep 20
done
sleep 10
[ -f $O/gate_a.json ] || step gate_a $S gate a
[ -f $O/start.json ] || step start $S start
for t in b c; do
  [ -f $O/gate_$t.json ] && continue
  step train_$t $S train $t
  step gate_$t $S gate $t
done
step candidate $S candidate
M=$(sed -n 's/.*"filter": "\([a-z0-9_]*\)".*/\1/p' $O/candidate.json)
map() { [ -f configs/hybrid_v2_map_${M}_$1.json ] || step map_$1 $PY -u scripts/hybrid_v2_eval.py fit-map --model $M --base $1; }
map x264_lowdelay
[ -f configs/hybrid_correction_$M.json ] || step units $PY -u scripts/hybrid_savings.py units --model $M
step score_x264_lowdelay $S score x264_lowdelay
step verdict $S verdict
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  map $b
  step score_$b $S score $b
done
step verdict $S verdict
log "STEP 3 QUEUE DONE"
