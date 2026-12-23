#!/bin/bash
# The fixed pilot on QSV low-delay, a base no filter trained on (user's decision of 2026-12-23,
# "Yes, queue it", after pilot_fix beat the shipped pilot on all four trained camera bases). Waits
# for full_fix's checks (run_fullfix.sh, PID given as $1) and starts only if they ended with
# "FULL_FIX CHECKS DONE": a stop or a failure there leaves this unstarted. Then, one heavy GPU job
# at a time: pilot_fix's own QSV map, its camera score, and the comparison with the shipped pilot
# (scripts/hybrid_pilot_fix.py qsv). The browser checks of both candidates need a visible browser
# and are run from the Claude session after this, not here. Every step resumes after a stop.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
E="$PY -u scripts/hybrid_v2_eval.py"
WAITPID=$1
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
[ -n "$WAITPID" ] || { log "pilot_fix QSV not started: no PID given"; exit 1; }
log "pilot_fix QSV queued: waiting for full_fix's checks (PID $WAITPID)"
while tasklist //FI "PID eq $WAITPID" //NH 2>/dev/null | grep -q " $WAITPID "; do sleep 60; done
l0=$(grep -n "full_fix checks queued" $L | tail -1 | cut -d: -f1)
if [ -z "$l0" ] || ! tail -n +$l0 $L | grep -q "FULL_FIX CHECKS DONE"; then
  log "pilot_fix QSV not started: full_fix's checks ended without FULL_FIX CHECKS DONE"; exit 1
fi
log "PILOT FIX QSV start"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
[ -f configs/hybrid_v2_map_pilot_fix_qsv_lowdelay.json ] || step fit-map --model pilot_fix --base qsv_lowdelay
step score --model pilot_fix --base qsv_lowdelay --set camera1080
$PY -u scripts/hybrid_pilot_fix.py qsv >> $L 2>&1 || { log "STOPPED: hybrid_pilot_fix.py qsv"; exit 1; }
log "PILOT FIX QSV DONE (browser checks next, from the Claude session)"
