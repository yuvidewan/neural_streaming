#!/usr/bin/env bash
# docs/PLAN_hybrid.md, amendment 1c part 1: download the 17 clips, check them, look for overlap with the training data.
# Started through WMI. Run again, it goes on where it stopped.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "/c/Users/Aditya/Desktop/Github/Real-Time Neural Video Compression" || exit 1
export PYTHONIOENCODING=utf-8
P=.venv/Scripts/python.exe; O=outputs/p22_final_test; L=$O/fetch.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> $L; }
say "started, PID $$"
ok=0; for t in 1 2 3; do if $P -u scripts/fetch_final_clips.py fetch >> $L 2>&1; then ok=1; break; fi; say "try $t did not finish"; sleep 60; done
[ $ok = 1 ] || { say "STOPPED: the download did not finish"; exit 1; }
$P -u scripts/fetch_final_clips.py check >> $L 2>&1 || { say "STOPPED: a clip is not as listed"; exit 1; }
$P -u scripts/fetch_final_clips.py overlap >> $L 2>&1 || { say "STOPPED: the overlap check failed"; exit 1; }
say "FINAL CLIPS DONE"
