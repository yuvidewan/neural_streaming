#!/bin/bash
# The H4 pilot check (docs/PLAN_hybrid.md, the user's decision of 2026-12-14): the pilot's
# integer filter (gate H2) scored like full v2 on every camera and screen setting of gate H4.
# One heavy job at a time; every score resumes from its saved points after a stop.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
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
log "pilot check chain start"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
# first the one setting gate H2 measured: a sanity check of the tool before the long part
[ -f configs/hybrid_v2_map_pilot_x264_lowdelay.json ] || step fit-map --model pilot --base x264_lowdelay
step score --model pilot --base x264_lowdelay --set camera1080
$E compare-pilot --check >> $L 2>&1 || { log "STOPPED: pilot check sanity check failed"; exit 1; }
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  [ -f configs/hybrid_v2_map_pilot_$b.json ] || step fit-map --model pilot --base $b
done
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  step score --model pilot --base $b --set camera1080
done
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  step score --model pilot --base $b --set screen
done
$E compare-pilot >> $L 2>&1 || { log "STOPPED: compare-pilot"; exit 1; }
log "PILOT CHECK DONE"
