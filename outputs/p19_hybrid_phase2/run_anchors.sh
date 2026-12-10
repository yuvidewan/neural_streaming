#!/bin/bash
# Phase 2 development anchors (amendment 1b), at below-normal priority next to training.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
L=outputs/p19_hybrid_phase2/anchors.log
FIVE=x264_lowdelay,x264_default,x264_veryfast_lowdelay,nvenc_lowlatency,qsv_lowdelay
echo "[$(date '+%m-%d %H:%M')] anchors start" >> $L
$PY -u scripts/hybrid_v2_eval.py anchors --set camera1080 --bases x264_default_visual,$FIVE >> $L 2>&1 || { echo "STOPPED: camera1080" >> $L; exit 1; }
for s in camera720 camera480 screen anim; do
  $PY -u scripts/hybrid_v2_eval.py anchors --set $s --bases $FIVE >> $L 2>&1 || { echo "STOPPED: $s" >> $L; exit 1; }
done
echo "[$(date '+%m-%d %H:%M')] ANCHORS DONE" >> $L
