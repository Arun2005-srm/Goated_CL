#!/usr/bin/env bash
# Runs on the DGX A100 server (172.16.0.32). Every training process uses ONE GPU (goated/gpu.py);
# "two GPUs" here means two runs side by side, one on GPU 0 and one on GPU 1.
#
#   bash scripts/dgx.sh setup        # once: venv with CUDA torch + requirements, then the tests
#   bash scripts/dgx.sh teachers     # train the stage teachers, split over GPU 0 and GPU 1
#   bash scripts/dgx.sh distill      # GPU 0: full model | GPU 1: same without exemplar replay
#                                    # (if teachers are still training it waits, then starts by itself)
#   bash scripts/dgx.sh all          # FULL PROJECT on Cityscapes -> BDD100K -> IDD -> ACDC rain:
#                                    # missing teachers -> every baseline and leave-one-out ablation,
#                                    # split over GPU 0 and GPU 1 -> one table
#   SEQ=3 bash scripts/dgx.sh all    # same, on the 3-domain sequence without ACDC rain
#   bash scripts/dgx.sh acdc         # 5-domain run (needs the ACDC rgb_anon images), GPU 0
#   bash scripts/dgx.sh status       # GPUs, running jobs, last log lines
#
# Jobs run with nohup, so they keep going after you log out.
# Everything is time-stamped with the launch time (YYYYmmdd-HHMMSS):
#   logs/<stamp>_<job>.log            (logs/<job>.log always links to the newest one)
#   runs/.../<stamp>_<name>/          single runs (train.py)
#   runs/driving_dil_acdc_rain/ablations_<stamp>/<preset>/ and ablation_table.md   (all)
#   (SEQ=3: runs/driving_dil_strong/ablations_<stamp>/...)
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
STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
SEQ=${SEQ:-acdc_rain}
if [ "$SEQ" = 3 ]; then   # sequence used by `all` / `sweep` / `table`
  SEQ_CFG=configs/driving_dil_strong.yaml; SEQ_OUT=runs/driving_dil_strong; SEQ_ROOTS=()
  SEQ_TEACHERS=(cityscapes bdd100k idd)
else
  SEQ_CFG=configs/driving_dil_acdc_rain.yaml; SEQ_OUT=runs/driving_dil_acdc_rain
  SEQ_ROOTS=(--set "domains.acdc_rain.root=$DATA/ACDC"); SEQ_TEACHERS=(cityscapes bdd100k idd acdc_rain)
fi
mkdir -p logs

# Baselines + leave-one-out presets of scripts/run_ablations.py, split over the two GPUs.
SWEEP_GPU0=(kl_only se2d finetune_supervised no_teacher_echo no_old_student_kd no_bn_prototypes goated_full)
SWEEP_GPU1=(self_distillation dose_style no_exemplar_buffer no_stats_aware_prototypes no_auto_domain_routing
            no_entropy_gated_fusion no_exemplar_replay)

bg() {  # bg <name> <cmd...>: run any command with nohup, time-stamped log + pid file
  local name=$1; shift
  nohup "$@" > "logs/${STAMP}_$name.log" 2>&1 &
  echo $! > "logs/$name.pid"
  ln -sfn "${STAMP}_$name.log" "logs/$name.log"
  echo "started $name (pid $!) -> logs/${STAMP}_$name.log"
}

wait_then() {  # wait_then <job-glob> <dgx.sh mode>: start <mode> once every <job-glob> job has ended
  bg "waiter_$2" bash -c "while (for f in logs/$1.pid; do kill -0 \"\$(cat \"\$f\")\" 2>/dev/null && exit 0; done; exit 1); do sleep 60; done; STAMP=$STAMP SEQ=$SEQ bash scripts/dgx.sh $2"
}

job() {  # job <name> <gpu> <args...>: start train.py in the background on one GPU
  local name=$1 gpu=$2; shift 2
  echo "GPU $gpu:"
  bg "$name" "$PY" -u train.py "$@" --set "gpu.id=$gpu"
}

running() {  # running <job-glob>: true if any job matching the glob is still alive
  local f
  for f in logs/$1.pid; do [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && return 0; done
  return 1
}

teachers_ready() {  # teachers_ready [names...]: default = the three of `distill`
  local t
  [ $# -gt 0 ] || set -- cityscapes bdd100k idd
  for t in "$@"; do [ -f "runs/driving_dil_acdc/teachers/$t.pt" ] || return 1; done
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
        wait_then 'teachers_*' distill
        echo "teachers are still training: distill will start by itself when they finish"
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
  all)
    if running 'sweep_*' || running 'waiter_*'; then echo "the full project is already running (bash scripts/dgx.sh status)"; exit 1; fi
    if ! teachers_ready "${SEQ_TEACHERS[@]}"; then
      if ! running 'teachers_*'; then
        if teachers_ready; then   # only a new teacher (ACDC rain) is missing: one short job on GPU 0
          job teachers_missing 0 --config "$SEQ_CFG" "${ROOTS[@]}" "${SEQ_ROOTS[@]}" "${TEACHERS[@]}" --only teachers
        else
          STAMP=$STAMP bash "$0" teachers
        fi
      fi
      wait_then 'teachers_*' sweep
      echo "teachers are training first; the ablation sweep starts by itself when they finish"
      exit 0
    fi
    STAMP=$STAMP SEQ=$SEQ exec bash "$0" sweep
    ;;
  sweep)  # used by `all`
    teachers_ready "${SEQ_TEACHERS[@]}" || { echo "teacher checkpoints missing (${SEQ_TEACHERS[*]}): check logs/teachers_*.log"; exit 1; }
    SW=$SEQ_OUT/ablations_$STAMP
    mkdir -p "$SW"
    common=(--config "$SEQ_CFG" "${ROOTS[@]}" "${SEQ_ROOTS[@]}" "${TEACHERS[@]}" --set teachers.train=false --into "$SW")
    echo "full project -> $SW"
    # Reuse finished `distill` runs (same config, data and teachers) instead of repeating ~7 h each.
    for pair in "full:goated_full" "no_exemplar_replay:no_exemplar_replay"; do
      src=$(ls -d "$SEQ_OUT"/goated_full/*_"${pair%%:*}" 2>/dev/null | sort | tail -n 1 || true)
      if [ -n "$src" ] && [ -f "$src/results.json" ] && [ ! -e "$SW/${pair##*:}" ]; then
        cp -r "$src" "$SW/${pair##*:}"; echo "reusing finished run $src as ${pair##*:}"
      fi
    done
    echo "GPU 0: ${SWEEP_GPU0[*]}"
    bg sweep_gpu0 "$PY" -u scripts/run_ablations.py "${common[@]}" --set gpu.id=0 --only "${SWEEP_GPU0[@]}"
    echo "GPU 1: ${SWEEP_GPU1[*]}"
    bg sweep_gpu1 "$PY" -u scripts/run_ablations.py "${common[@]}" --set gpu.id=1 --only "${SWEEP_GPU1[@]}"
    wait_then 'sweep_gpu*' table
    ;;
  table)  # used by `all`: combined table over both GPUs' runs (trains nothing that already finished)
    SW=$SEQ_OUT/ablations_$STAMP
    "$PY" scripts/run_ablations.py --config "$SEQ_CFG" "${ROOTS[@]}" "${SEQ_ROOTS[@]}" "${TEACHERS[@]}" \
      --set teachers.train=false --set gpu.id=0 --into "$SW" --only "${SWEEP_GPU0[@]}" "${SWEEP_GPU1[@]}"
    echo "table: $SW/ablation_table.md"
    ;;
  acdc)
    # Trains the two ACDC teachers (cityscapes/bdd100k/idd ones are reused), then distils all 5 stages.
    job acdc_full 0 --config configs/driving_dil_acdc.yaml "${ROOTS[@]}" "${ACDC_ROOTS[@]}" "${TEACHERS[@]}" --name full
    ;;
  status)
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
    pgrep -af "bin/python -u (train|scripts/run_ablations).py" | cut -c1-160 || echo "no training running"
    for f in logs/*.pid; do n=$(basename "$f" .pid); running "$n" && echo "RUNNING $n -> $(readlink "logs/$n.log")"; done
    for f in logs/*.log; do [ -L "$f" ] && running "$(basename "$f" .log)" && { echo "== $f"; tr '\r' '\n' < "$f" | grep -v '^\s*$' | tail -n 3; }; done
    true
    ;;
  *) sed -n '2,23p' "$0"; exit 1 ;;
esac
