#!/usr/bin/env bash
# 2026-12-08: rerun of chain step 6 after the channels-last fix (p4_gate3.encode_sequence).
# The first run's streams did not decode (PSNR 7-15 dB); its file is kept as ours_broken.json.
cd "$(dirname "$0")/../.."
set -uo pipefail
export PYTHONIOENCODING=utf-8
O=outputs/p16_budget_pilot
PY=.venv/Scripts/python.exe
M=C:/pilot_scratch/dev/manifest.json
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $O/chain.log; }
[ -f $O/ours_broken.json ] || mv $O/ours.json $O/ours_broken.json
[ -f $O/ours_broken.log ] || mv $O/ours.log $O/ours_broken.log
$PY -u scripts/fair_eval.py ours --manifest $M --out $O/ours.json --streams C:/pilot_scratch/our_streams \
    >> $O/ours.log 2>&1 || { log "STOPPED: current codec rerun failed"; exit 1; }
log "current codec rerun done"
$PY -u scripts/fair_eval.py anchors --manifest $M --store $O/anchors.json --streams C:/pilot_scratch/anchor_streams \
    --cover $O/ours.json >> $O/anchors.log 2>&1 || { log "STOPPED: anchor extension failed"; exit 1; }
$PY -u scripts/fair_eval.py report --manifest $M --store $O/anchors.json --test $O/ours.json \
    --out $O/report_ours.json > $O/report_ours.txt 2>&1
log "current codec report done"
