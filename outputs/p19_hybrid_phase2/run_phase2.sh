#!/bin/bash
# Phase 2 (amendments 1b, 1b-2), one heavy GPU job at a time: full and light training, then
# gate H4 (maps, scores, verdict), then temporal training and gate H5, then the two upscalers.
# Every step resumes after a stop; a training run that fails is restarted from its last save.
export PATH="/usr/bin:/bin:/mingw64/bin:$PATH"   # a shell started from Windows has no Unix PATH
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
O=outputs/p19_hybrid_phase2
L=$O/phase2.log
T=$O/train.log
E="$PY -u scripts/hybrid_v2_eval.py"
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $L; }
# python processes only (the PowerShell query's own command line contains the script name);
# a run that has exited but is still listed (see guard.ps1) does not count
running() { powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'hybrid_v2_train' -and (\$g = Get-Process -Id \$_.ProcessId -ErrorAction SilentlyContinue) -and -not \$g.HasExited }) { exit 0 } else { exit 1 }"; }
# every minute: free the chain from a run stuck on exit after a GPU error (guard.ps1)
guard() { while true; do powershell.exe -NoProfile -File "$(cygpath -w $O/guard.ps1)" -State "C:\hybrid_scratch\guard.state" >> $L 2>&1; sleep 60; done; }
train() {
  m=$1
  grep -q "\"done\": true" C:/hybrid_scratch/v2_$m/state.json 2>/dev/null && return 0
  for attempt in $(seq 1 20); do
    log "train $m (attempt $attempt)"
    echo "[$(date '+%m-%d %H:%M')] train $m start (attempt $attempt)" >> $T
    $PY -u scripts/hybrid_v2_train.py --model $m --out C:/hybrid_scratch/v2_$m >> $T 2>&1 && { cp C:/hybrid_scratch/v2_$m/state.json $O/train_${m}_state.json; return 0; }
    log "train $m attempt $attempt failed; resuming in 5 min"
    sleep 300
  done
  log "STOPPED: train $m failed 20 times"; exit 1
}
# eval steps resume where they stopped, so a failed one is tried again (three times in all)
step() {
  for attempt in 1 2 3; do
    log "$*"
    $E "$@" >> $O/eval.log 2>&1 && return 0
    [ $attempt -lt 3 ] && { log "failed (attempt $attempt): $*; again in 5 min"; sleep 300; }
  done
  log "STOPPED: $*"; exit 1
}
log "phase 2 chain start"
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
while running; do sleep 60; done          # a training run started by the earlier chain
train full
train light
# anchors only now, with nothing else running (next to training they ran the PC out of memory)
FIVE=x264_lowdelay,x264_default,x264_veryfast_lowdelay,nvenc_lowlatency,qsv_lowdelay
step anchors --set camera1080 --bases x264_default_visual,$FIVE
for s in camera720 camera480 screen anim; do step anchors --set $s --bases $FIVE; done
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay x264_default_visual; do
  [ -f configs/hybrid_v2_map_full_$b.json ] || step fit-map --model full --base $b
done
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  [ -f configs/hybrid_v2_map_light_$b.json ] || step fit-map --model light --base $b
done
step score --model full --base x264_lowdelay --set camera1080 --full
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay x264_default_visual; do
  step score --model full --base $b --set camera1080
done
for s in screen anim; do for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  step score --model full --base $b --set $s
done; done
for s in camera720 camera480; do for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency qsv_lowdelay; do
  step score --model light --base $b --set $s
done; done
$E verdict-h4 >> $L 2>&1
log "H4 DONE"
# The user's decision (2026-12-14): full v2 scored -4.14% on camera x264 low-delay, behind the
# pilot, so the chain stops after the H4 verdict and the rest waits for the re-plan.
log "stopped after H4: re-plan with the user before the temporal run"
exit 0
train temporal
for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
  [ -f configs/hybrid_v2_map_temporal_$b.json ] || step fit-map --model temporal --base $b
done
step score --model temporal --base x264_lowdelay --set camera1080 --full
for b in x264_default x264_veryfast_lowdelay nvenc_lowlatency; do step score --model temporal --base $b --set camera1080; done
for s in screen anim; do for b in x264_lowdelay x264_default x264_veryfast_lowdelay nvenc_lowlatency; do
  step score --model temporal --base $b --set $s
done; done
$E verdict-h5 >> $L 2>&1
log "H5 DONE"
train up_full
train up_light
log "PHASE 2 TRAINING AND H4/H5 DONE"
