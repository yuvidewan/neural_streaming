#!/bin/bash
# After the rebuilt networks are trained: try the final test's program on development and generated clips.
# None of the test's own videos is opened. Results: outputs/p22_final_test/runs/{dev,trial}.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH" PYTHONIOENCODING=utf-8
cd "/c/Users/Aditya/Desktop/Github/Real-Time Neural Video Compression" || exit 1
PY=.venv/Scripts/python.exe; L=outputs/p22_final_test/trial.log; T="$PY -W ignore -u scripts/final_test.py"
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$L"; }
say "waiting for the rebuilt networks"
until grep -q "REBUILT NETWORKS DONE\|STOPPED" outputs/p22_final_test/rebuilt.log; do sleep 60; done
grep -q "REBUILT NETWORKS DONE" outputs/p22_final_test/rebuilt.log || { say "TRIAL STOPPED: the networks are not trained"; exit 1; }
step() { say "$1"; shift; "$@" >> "$L" 2>&1 || { say "TRIAL STOPPED"; exit 1; }; }
step "development videos: gate S4's numbers again" $T run --suite dev --only 'filter/.*(CityAlley|screen1001|04320)' --values 20,32,44 --give-up 3
step "compare with gate S4" $T repeat
step "development videos: the other kinds of jobs" $T run --suite dev --only '(reference|sizes|cbr)/.*(CityAlley|04320)' --values 8,20,32,46,3000,8000 --give-up 3
step "generated clips with odd sizes and frame rates" $T make-trial
step "every kind of job on them" $T run --suite trial --values 8,20,32,44,3000,8000 --give-up 3
step "tables" $T report --suite trial --values 8,20,32,44,3000,8000
step "streams for the players" $T streams --suite trial
say "TRIAL DONE"
