#!/usr/bin/env bash
# Runs on the DGX A100 server (172.16.0.32). Every training process uses ONE GPU (goated/gpu.py);
# "two GPUs" here means two runs side by side, one on GPU 0 and one on GPU 1.
#
#   bash scripts/dgx.sh setup        # once: venv with CUDA torch + requirements, then the tests
#   bash scripts/dgx.sh teachers     # train the stage teachers, split over GPU 0 and GPU 1
#   bash scripts/dgx.sh distill      # GPU 0: full model | GPU 1: same without exemplar replay
#                                    # (if teachers are still training it waits, then starts by itself)
#   bash scripts/dgx.sh acdc         # 5-domain run (needs the ACDC rgb_anon images), GPU 0
#   bash scripts/dgx.sh status       # GPUs, running jobs, last log lines
#
# Jobs run with nohup, so they keep going after you log out. Logs: logs/<job>.log
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:-/raid/workspace/city_datasets}
ROOTS=(
  --set "domains.cityscapes.root=$DATA/cityscapes"
  --set "domains.bdd100k.root=$DATA/BDD_100K/bdd100k_seg/bdd100k/seg"
  --set "domains.idd.root=$DATA/cl_datasets/IDD"
)
ACDC_ROOTS=(--set "domains.acdc_rain.root=$DATA/ACDC" --set "domains.acdc_night.root=$DATA/ACDC")
# Teachers are shared by every run below and by the later 5-domain ACDC run.
TEACHERS=(--set "teachers.dir=runs/driving_dil_acdc/teachers")
PY=.venv/bin/python
mkdir -p logs

job() {  # job <name> <gpu> <args...>: start train.py in the background on one GPU
  local name=$1 gpu=$2; shift 2
  nohup "$PY" -u train.py "$@" --set "gpu.id=$gpu" > "logs/$name.log" 2>&1 &
  echo $! > "logs/$name.pid"
  echo "started $name on GPU $gpu (pid $!) -> logs/$name.log"
}

running() {  # running <job-glob>: true if any job matching the glob is still alive
  local f
  for f in logs/$1.pid; do [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && return 0; done
  return 1
}

teachers_ready() {
  local t
  for t in cityscapes bdd100k idd; do [ -f "runs/driving_dil_acdc/teachers/$t.pt" ] || return 1; done
}

case "${1:-}" in
  setup)
    [ -x "$PY" ] && "$PY" -c "import torch" 2>/dev/null || {
      python3 -m venv .venv
      "$PY" -m pip install -U pip
      "$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
    }
    "$PY" -m pip install -r requirements.txt
    "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"
    "$PY" -m pytest -q tests
    ;;
  teachers)
    if running 'teachers_*'; then echo "teacher jobs are already running (bash scripts/dgx.sh status)"; exit 1; fi
    # GPU 0: cityscapes then bdd100k teachers. GPU 1: idd teacher. Each run also checks the data.
    job teachers_cs_bdd 0 --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" --only teachers \
      --set "protocol.stages=[{name: cityscapes, teacher: cityscapes}, {name: bdd100k, teacher: bdd100k}]"
    job teachers_idd 1 --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" --only teachers \
      --set "protocol.stages=[{name: idd, teacher: idd}]"
    ;;
  distill)
    # Needs all three teachers. Same data, seed and teachers; only component 10 differs.
    if running 'distill_*'; then echo "distill jobs are already running (bash scripts/dgx.sh status)"; exit 1; fi
    if ! teachers_ready; then
      if running 'teachers_*'; then
        nohup bash -c 'while (for f in logs/teachers_*.pid; do kill -0 "$(cat "$f")" 2>/dev/null && exit 0; done; exit 1); do sleep 60; done; bash scripts/dgx.sh distill' \
          > logs/distill_waiter.log 2>&1 &
        echo "teachers are still training: distill will start by itself when they finish (logs/distill_waiter.log)"
        exit 0
      fi
      echo "teacher checkpoints missing in runs/driving_dil_acdc/teachers and no teacher job running:"
      echo "check logs/teachers_*.log, then run: bash scripts/dgx.sh teachers"
      exit 1
    fi
    job distill_full 0 --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" \
      --set teachers.train=false --name full
    job distill_no_replay 1 --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" \
      --set teachers.train=false --set components.exemplar_replay=false --name no_exemplar_replay
    ;;
  acdc)
    # Trains the two ACDC teachers (cityscapes/bdd100k/idd ones are reused), then distils all 5 stages.
    job acdc_full 0 --config configs/driving_dil_acdc.yaml "${ROOTS[@]}" "${ACDC_ROOTS[@]}" "${TEACHERS[@]}" --name full
    ;;
  status)
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
    pgrep -af "bin/python -u train.py" || echo "no train.py running"
    for f in logs/*.log; do [ -f "$f" ] && { echo "== $f"; tail -n 3 "$f"; }; done
    ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
