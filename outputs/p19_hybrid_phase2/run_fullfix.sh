#!/bin/bash
# full_fix's remaining gate-H4 scores (user's decision of 2026-12-22, "Yes, queue them", after it
# beat shipped full v2 on all 12 trained settings). Waits for pilot_fix's follow-up
# (run_pilotfix.sh, PID given as $1) and starts only if that ended with "PILOT FIX BASES DONE": a
# stop or a failure there leaves this unstarted. Then, one heavy GPU job at a time: full_fix's own
# maps on QSV low-delay and on x264 default with its visual tuning, its QSV scores (camera, screen,
# animation), its camera score with VMAF NEG, and the comparison with shipped full v2
# (scripts/hybrid_full_fix.py checks). The browser checks (bit-exactness on both GPUs, H3's protocol
# on the RTX) need a visible browser and are run from the Claude session after this, not here.
# Every step resumes after a stop.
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
[ -n "$WAITPID" ] || { log "full_fix checks not started: no PID given"; exit 1; }
log "full_fix checks queued: waiting for the pilot_fix follow-up (PID $WAITPID)"
while tasklist //FI "PID eq $WAITPID" //NH 2>/dev/null | grep -q " $WAITPID "; do sleep 60; done
l0=$(grep -n "pilot_fix follow-up queued" $L | tail -1 | cut -d: -f1)
if [ -z "$l0" ] || ! tail -n +$l0 $L | grep -q "PILOT FIX BASES DONE"; then
  log "full_fix checks not started: the pilot_fix follow-up ended without PILOT FIX BASES DONE"; exit 1
fi
log "FULL_FIX CHECKS start (QSV and VMAF NEG)"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
for b in qsv_lowdelay x264_default_visual; do
  [ -f configs/hybrid_v2_map_full_fix_$b.json ] || step fit-map --model full_fix --base $b
done
for s in camera1080 screen anim; do step score --model full_fix --base qsv_lowdelay --set $s; done
step score --model full_fix --base x264_default_visual --set camera1080
$PY -u scripts/hybrid_full_fix.py checks >> $L 2>&1 || { log "STOPPED: hybrid_full_fix.py checks"; exit 1; }
log "FULL_FIX CHECKS DONE (browser checks next, from the Claude session)"
