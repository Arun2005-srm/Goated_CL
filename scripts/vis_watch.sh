#!/usr/bin/env bash
# Make the figures of every experiment as soon as it finishes, while the others keep training.
#   SW=runs/cs_idd_bdd_rain_hr/<stamp> GPU=5 nohup setsid bash scripts/vis_watch.sh > logs/vis_watch.log 2>&1 &
# Every 5 minutes: each <SW>/<experiment>/ with results.json and no figures/.done gets
#   scripts/visualize.py (curves + inference figures: confusion, t-SNE, predictions)
# and then the comparison graphs of all finished experiments (scripts/compare_runs.py -> <SW>/figures).
# Stops once no sweep job is running and every finished experiment has its figures.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${SW:?set SW=<sweep folder>}"
GPU=${GPU:-5}
MAX_IMAGES=${MAX_IMAGES:-200}   # images per domain for the inference figures (keeps it to ~1 h)
PY=.venv/bin/python

alive() { local f; for f in logs/sweep_gpu*.pid; do [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && return 0; done; return 1; }

while :; do
  made=0
  for d in "$SW"/*/; do
    [ -f "$d/results.json" ] && [ ! -f "$d/figures/.done" ] || continue
    echo "[$(date '+%F %T')] figures: $d"
    if CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/visualize.py --run "$d" --max-images "$MAX_IMAGES"; then
      touch "$d/figures/.done"; made=1
    else
      echo "[vis_watch] visualize failed for $d"; mkdir -p "$d/figures"; touch "$d/figures/.done"
    fi
  done
  if [ $made = 1 ]; then
    "$PY" scripts/compare_runs.py --sweep "$SW" && echo "[$(date '+%F %T')] comparison graphs: $SW/figures"
  fi
  if ! alive; then
    pending=0
    for d in "$SW"/*/; do [ -f "$d/results.json" ] && [ ! -f "$d/figures/.done" ] && pending=1; done
    [ $pending = 0 ] && { echo "[vis_watch] all done"; exit 0; }
  fi
  sleep 300
done
