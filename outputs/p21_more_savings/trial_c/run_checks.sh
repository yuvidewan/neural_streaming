#!/bin/bash
# Trial C's checks before it becomes the camera filter (docs/PLAN_more_savings.md, "Trial C into the project"),
# after the light filter's run (step3/run_light.sh). One heavy job at a time. A missed mark does not stop the
# others. A check that gave a result is not run again; a stopped VMAF NEG scoring goes on where it was.
# The Chrome checks need the screen on and unlocked.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
O=outputs/p21_more_savings/trial_c
L=outputs/p21_more_savings/step3/light.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/checks.log; }
# step RESULT ARGUMENTS...: once, unless its result is there; "-" for a step that finds out by itself
step() {
  result=$1; shift
  [ "$result" != - ] && [ -f "$result" ] && return 0
  log "$*"
  $PY -W ignore -u scripts/hybrid_new_filter.py "$@" >> $O/checks_$1${2:+_$2}.log 2>&1; code=$?
  [ $code = 0 ] || log "  $* ended with $code"
  return $code
}
log "checks queued behind the light filter's run"
until tail -1 $L | grep -q "LIGHT RUN DONE"; do
  tail -1 $L | grep -q "STOPPED" && { log "STOPPED: the light filter's run stopped, no check was started"; exit 1; }
  sleep 20
done
sleep 10
step - neg || { log "neg again in 5 min"; sleep 300; step - neg; }
if [ ! -f C:/hybrid_scratch/web/new_s3_c_speed_1080p60.ts ]; then step - streams || { log "STOPPED: no test streams"; exit 1; }; fi
step outputs/p20_hybrid_phase3/new_s3_c_verdict.json sender
for g in rtx intel; do
  step $O/exact_old_$g.json exact $g
  step $O/bitexact_s3_c_$g.json bits $g
done
step $O/speed_rtx.json speed
step - verdict
log "TRIAL C CHECKS DONE"
