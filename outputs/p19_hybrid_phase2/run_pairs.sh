#!/bin/bash
# Phase-2 training pairs (amendments 1b, 1b-2 and the label addendum), one heavy job at a time.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
L=outputs/p19_hybrid_phase2/pairs.log
B=scripts/hybrid_v2_pairs.py
echo "[$(date '+%m-%d %H:%M')] pairs start" >> $L
$PY -u $B --sets davis_v2,vimeo4_v2,vimeo5_v2,davis360_v2,screen_v2 --out D:/hybrid_pairs --workers 8 >> $L 2>&1 || { echo "STOPPED: camera/screen pairs failed" >> $L; exit 1; }
$PY -u $B --sets up_davis,up_vimeo4,up_vimeo5,up_screen --out C:/hybrid_scratch/pairs_v2 --workers 8 >> $L 2>&1 || { echo "STOPPED: upscaler pairs failed" >> $L; exit 1; }
until grep -q "FETCH DONE\|FETCH STOPPED" C:/hybrid_scratch/cosmos_fetch.log; do sleep 60; done
grep -q "FETCH DONE" C:/hybrid_scratch/cosmos_fetch.log || { echo "STOPPED: the Cosmos download did not finish" >> $L; exit 1; }
$PY -u $B --anim-dev C:/hybrid_scratch/anim_dev --sets anim_v2,anim_half_v2 --out D:/hybrid_pairs --workers 8 >> $L 2>&1 || { echo "STOPPED: animation pairs failed" >> $L; exit 1; }
$PY -u $B --sets up_anim --out C:/hybrid_scratch/pairs_v2 --workers 8 >> $L 2>&1 || { echo "STOPPED: upscaler animation pairs failed" >> $L; exit 1; }
echo "[$(date '+%m-%d %H:%M')] PAIRS DONE" >> $L
