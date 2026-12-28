#!/bin/bash
# The new light filter's checks before it becomes the filter for 720 lines or less (docs/PLAN_more_savings.md, last
# section), after its plain encodes (plain_*.log). One heavy job at a time; the two scorings of "content" share the
# graphics card, nothing in them is timed. A missed mark does not stop the others. A check that gave a result is not
# run again; stopped scorings go on where they were. The Chrome checks need the screen on and unlocked.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
O=outputs/p21_more_savings/light_fix
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/checks.log; }
# step RESULT ARGUMENTS...: once, unless its result is there; "-" for a step that finds out by itself
step() {
  result=$1; shift
  [ "$result" != - ] && [ -f "$result" ] && return 0
  log "$*"
  $PY -W ignore -u scripts/hybrid_new_filter.py --filter light_fix "$@" >> $O/checks_$1${2:+_$2}.log 2>&1; code=$?
  [ $code = 0 ] || log "  $* ended with $code"
  return $code
}
plain() { log "plain $1"; $PY -u scripts/hybrid_v2_eval.py anchors --set $1 --bases $2 >> $O/plain_$1.log 2>&1 || log "  plain $1 ended with $?"; }
log "checks queued"
# made already or still being made by another process (never two writers of one file): go on when it is gone
while powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'hybrid_v2_eval.py anchors' }) { exit 1 }"; [ $? != 0 ]; do sleep 15; done
FIVE=x264_lowdelay,x264_default,x264_veryfast_lowdelay,nvenc_lowlatency,qsv_lowdelay
plain screen720 $FIVE; plain anim720 $FIVE; plain camera720 x264_default_visual
both() { step - content light_fix & a=$!; step - content light & b=$!; wait $a; x=$?; wait $b && [ $x = 0 ]; }
both || { log "content again in 1 min"; sleep 60; both; }
step - neg || { log "neg again in 1 min"; sleep 60; step - neg; }
if [ ! -f C:/hybrid_scratch/web/new_light_fix_speed_720p30.ts ]; then step - streams || { log "STOPPED: no test streams"; exit 1; }; fi
step outputs/p20_hybrid_phase3/new_light_fix_verdict.json sender
for g in rtx intel; do
  step $O/exact_old_$g.json exact $g
  step $O/bitexact_light_fix_$g.json bits $g
done
step $O/speed_intel.json speed
step - verdict
log "LIGHT FILTER CHECKS DONE"
