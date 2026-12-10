#!/bin/bash
# Gate H7 (amendment 1b-2), after the phase-2 chain has trained both upscalers.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
E="$PY -u scripts/hybrid_v2_eval.py"
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $L; }
step() { log "$*"; $E "$@" >> $O/eval.log 2>&1 || { log "STOPPED: $*"; exit 1; }; }
# only lines written after this script starts (an earlier chain's STOPPED line stays in the log)
START=$(wc -l < $L)
new_lines() { tail -n +$((START + 1)) $L; }
until new_lines | grep -q "PHASE 2 TRAINING AND H4/H5 DONE\|STOPPED"; do sleep 120; done
new_lines | grep -q "PHASE 2 TRAINING AND H4/H5 DONE" || exit 1
for mb in "up_full x264_lowdelay" "up_full nvenc_lowlatency" "up_light x264_lowdelay" \
          "full nvenc_lowlatency" "full x264_lowdelay" "light x264_lowdelay"; do
  set -- $mb
  [ -f configs/hybrid_v2_map_$1_$2.json ] || step fit-map --model $1 --base $2
done
for sb in "camera1080 x264_lowdelay" "screen x264_lowdelay" "anim x264_lowdelay" \
          "camera1080 nvenc_lowlatency" "camera720 x264_lowdelay"; do
  set -- $sb
  step h7 --set $1 --base $2
done
$E verdict-h7 >> $L 2>&1
log "H7 DONE"
