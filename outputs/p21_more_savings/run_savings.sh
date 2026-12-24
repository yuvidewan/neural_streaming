#!/bin/bash
# Steps 1 and 2a of docs/PLAN_more_savings.md: two scorers side by side, each retried after a failure; resumes.
cd "/c/Users/Aditya/Desktop/Github/Real-Time Neural Video Compression" || exit 1
L=outputs/p21_more_savings; mkdir -p $L
work() {
  for try in 1 2 3 4; do
    echo "$(date '+%F %T') part $1 try $try" >> $L/run.log
    .venv/Scripts/python.exe -u -W ignore scripts/hybrid_savings.py score --part $1/2 >> $L/score_$1.log 2>&1 && { echo "$(date '+%F %T') part $1 done" >> $L/run.log; return 0; }
    sleep 60
  done
  echo "$(date '+%F %T') part $1 GAVE UP" >> $L/run.log; return 1
}
work 0 & sleep 20; work 1 & wait
.venv/Scripts/python.exe -W ignore scripts/hybrid_savings.py verdict >> $L/run.log 2>&1
echo "$(date '+%F %T') SAVINGS RUN DONE" >> $L/run.log
