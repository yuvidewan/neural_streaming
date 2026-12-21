#!/bin/bash
# The fixed pilot's follow-up (user's decision of 2026-12-21, "Yes, queue them", after pilot_fix
# met its rule: -6.76% vs the shipped pilot's -6.07% on x264 low-delay camera). Waits for the H5
# chain (run_h5b.sh, PID given as $1) and starts only if it ended with "H5 CHAIN DONE": a stop
# or a failure there leaves this unstarted. Then, one heavy GPU job at a time: pilot_fix's own
# maps and camera scores on the other three trained bases, and the four-base comparison with the
# shipped pilot (scripts/hybrid_pilot_fix.py camera). The browser checks (bit-exactness on both
# GPUs, H3's reported pilot runs on the RTX) need a visible browser and are run from the Claude
# session after this, not here. Every step resumes after a stop.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
E="$PY -u scripts/hybrid_v2_eval.py"
H5PID=$1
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
log "pilot_fix follow-up queued: waiting for the H5 chain (PID $H5PID)"
while tasklist //FI "PID eq $H5PID" //NH 2>/dev/null | grep -q " $H5PID "; do sleep 60; done
l0=$(grep -n "H5 chain start" $L | tail -1 | cut -d: -f1)
if ! tail -n +$l0 $L | grep -q "H5 CHAIN DONE"; then
  log "pilot_fix follow-up not started: the H5 chain ended without H5 CHAIN DONE"; exit 1
fi
log "PILOT FIX FOLLOW-UP start (other camera bases)"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
  [ -f configs/hybrid_v2_map_pilot_fix_$b.json ] || step fit-map --model pilot_fix --base $b
  step score --model pilot_fix --base $b --set camera1080
done
$PY -u scripts/hybrid_pilot_fix.py camera >> $L 2>&1 || { log "STOPPED: hybrid_pilot_fix.py camera"; exit 1; }
log "PILOT FIX BASES DONE (browser checks next, from the Claude session)"
