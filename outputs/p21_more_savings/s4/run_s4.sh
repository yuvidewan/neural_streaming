#!/bin/bash
# Gate S4 (docs/PLAN_more_savings.md, last section): the repeated points, the missing scores one after the other (two side by side
# gain nothing: each runs at half speed), the verdict. Started again, it goes on where it was.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/../../.."
PY=.venv/Scripts/python.exe
O=outputs/p21_more_savings/s4
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/s4.log; }
log "gate S4 started"
if [ ! -f $O/repeat.json ]; then
  log "repeat"
  $PY -W ignore -u scripts/hybrid_s4.py repeat >> $O/repeat.log 2>&1 || { log "STOPPED: a repeated score failed or differs"; exit 1; }
fi
for try in 1 2 3; do
  log "score, try $try"
  $PY -W ignore -u scripts/hybrid_s4.py score >> $O/score.log 2>&1 && break
  [ $try = 3 ] && { log "STOPPED: scoring failed three times"; exit 1; }
  sleep 60
done
log "verdict"
$PY -W ignore -u scripts/hybrid_s4.py verdict >> $O/s4.log 2>&1; log "verdict ended with $?"
log "GATE S4 DONE"
