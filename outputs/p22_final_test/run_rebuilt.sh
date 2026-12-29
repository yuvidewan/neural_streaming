#!/usr/bin/env bash
# docs/PLAN_hybrid.md, amendment 1c part 2, section 4: train the rebuilt small post-processor, first for full-size
# frames, then for half-size frames (4 hours each, 8 at most). Started through WMI. Run again, it goes on where it stopped.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "/c/Users/Aditya/Desktop/Github/Real-Time Neural Video Compression" || exit 1
export PYTHONIOENCODING=utf-8
P=.venv/Scripts/python.exe; L=outputs/p22_final_test/rebuilt.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> $L; }
say "started, PID $$"
for size in full half; do
  ok=0
  for t in 1 2 3 4 5; do
    say "$size size, try $t"
    if $P -u scripts/hybrid_rebuilt.py --size $size --out C:/hybrid_scratch/rebuilt_$size >> $L 2>&1; then ok=1; break; fi
    say "$size size stopped"; sleep 60
  done
  [ $ok = 1 ] || { say "STOPPED: $size size failed 5 times"; exit 1; }
done
say "REBUILT NETWORKS DONE"
