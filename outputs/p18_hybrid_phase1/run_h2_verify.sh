#!/bin/bash
# Gate H2 (bit-exactness part): after the H2 chain, compare the browser's hashes of all 52
# development streams (Intel UHD, web_h2_verify_all.json) with ffmpeg's decode and the exact
# integer reference on the RTX.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p18_hybrid_phase1
L=$O/h2_verify.log
N=$(grep -n "H2 start" $O/h2.log | tail -1 | cut -d: -f1)
until tail -n +$N $O/h2.log | grep -q "H2 chain done\|STOPPED"; do sleep 30; done
echo "[$(date '+%m-%d %H:%M')] verify start" >> $L
$PY -u scripts/hybrid.py verify-web --results $O/web_h2_verify_all.json --tables C:/hybrid_scratch/h2_int/int_tables.npz \
  --streams C:/hybrid_scratch/web/dev_streams --out $O/h2_bitexact.json --device cuda >> $L 2>&1 || { echo "STOPPED: verify failed" >> $L; exit 1; }
echo "[$(date '+%m-%d %H:%M')] verify done" >> $L
