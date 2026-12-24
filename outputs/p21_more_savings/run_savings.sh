#!/bin/bash
# Steps 1 and 2a of docs/PLAN_more_savings.md: every score, retried after a failure; resumes finished points.
# (Two scorers side by side were tried: each ran at half speed, so nothing was gained.)
cd "/c/Users/Aditya/Desktop/Github/Real-Time Neural Video Compression" || exit 1
L=outputs/p21_more_savings; mkdir -p $L
ok=0
for try in 1 2 3 4; do
  echo "$(date '+%F %T') scoring, try $try" >> $L/run.log
  .venv/Scripts/python.exe -u -W ignore scripts/hybrid_savings.py score >> $L/score.log 2>&1 && { ok=1; break; }
  sleep 60
done
[ $ok = 1 ] || { echo "$(date '+%F %T') GAVE UP" >> $L/run.log; exit 1; }
.venv/Scripts/python.exe -W ignore scripts/hybrid_savings.py verdict >> $L/run.log 2>&1
echo "$(date '+%F %T') SAVINGS RUN DONE" >> $L/run.log
