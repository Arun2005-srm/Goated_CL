#!/usr/bin/env bash
# Runs on the DGX A100 server (172.16.0.32). Every training process uses ONE GPU (goated/gpu.py);
# "two GPUs" means two runs side by side. Pick the pair with GPUS (default "0 1"), e.g. GPUS="5 6".
#
#   bash scripts/dgx.sh setup              # once: venv with CUDA torch + requirements, then the tests
#   GPUS="5 6" bash scripts/dgx.sh all     # FULL PROJECT: Cityscapes -> IDD -> BDD100K -> ACDC rain
#        new teachers trained from scratch for this launch (2 per GPU)
#        -> every baseline + leave-one-out ablation (half per GPU)
#        -> ablation table, comparison graphs, research figures of every experiment
#        Everything of one launch is in runs/cs_idd_bdd_rain/<stamp>/
#   SEQ=hr GPUS="5 6" ... all            # HIGH-RES main experiments (1024x2048, 30 epochs per stage):
#        fresh teachers -> goated_full, finetune_supervised, se2d, dose_style -> report
#        everything in runs/cs_idd_bdd_rain_hr/<stamp>/
#   SEQ=hr15 GPUS="5 6" ... teachers_only  # 15-class protocol: only the 4 teachers
#   SEQ=hr15 GPUS="5 6" STAMP=<stamp> ... all  # then the 4 main experiments with those teachers
#   SEQ=all|rain|3 ... all                 # older sequences (CS->BDD->IDD[->rain[->night]]) with the
#                                          # shared teachers in runs/driving_dil_acdc/teachers
#   bash scripts/dgx.sh status             # GPUs, running jobs, last log lines
#   bash scripts/dgx.sh teachers | distill # older single steps on the 3-domain sequence
#
# Jobs run with nohup, so they keep going after you log out.
# Everything is time-stamped with the launch time (YYYYmmdd-HHMMSS):
#   logs/<stamp>_<job>.log                 (logs/<job>.log always links to the newest one)
#   runs/cs_idd_bdd_rain/<stamp>/teachers/                   the teachers of this launch
#   runs/cs_idd_bdd_rain/<stamp>/<experiment>/               checkpoints, metrics, plots, figures/
#   runs/cs_idd_bdd_rain/<stamp>/ablation_table.md, figures/ comparison of all experiments
#   (older SEQ values: runs/<sequence>/ablations_<stamp>/...)
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:-/raid/workspace/city_datasets}
ROOTS=(
  --set "domains.cityscapes.root=$DATA/cityscapes"
  --set "domains.bdd100k.root=$DATA/BDD_100K/bdd100k_seg/bdd100k/seg"
  --set "domains.idd.root=$DATA/cl_datasets/IDD"
)
PY=.venv/bin/python
STAMP=${STAMP:-$(date +%Y%m%d-%H%M%S)}
read -r GA GB <<< "${GPUS:-0 1}"
GPUS="$GA $GB"
SEQ=${SEQ:-main}
TDIR=runs/driving_dil_acdc/teachers   # teachers shared by the older sequences and teachers/distill
case "$SEQ" in
  main) SEQ_CFG=configs/cs_idd_bdd_rain.yaml;       SEQ_OUT=runs/cs_idd_bdd_rain
        SEQ_ROOTS=(--set "domains.acdc_rain.root=$DATA/ACDC"); SEQ_TEACHERS=(cityscapes idd bdd100k acdc_rain)
        TDIR=$SEQ_OUT/$STAMP/teachers ;;   # fresh teachers for every launch
  hr15) SEQ_CFG=configs/cs_idd_bdd_rain_hr15.yaml;  SEQ_OUT=runs/cs_idd_bdd_rain_hr15  # 15 classes, high-res
        SEQ_ROOTS=(--set "domains.acdc_rain.root=$DATA/ACDC"); SEQ_TEACHERS=(cityscapes idd bdd100k acdc_rain)
        TDIR=$SEQ_OUT/$STAMP/teachers ;;
  hr)   SEQ_CFG=configs/cs_idd_bdd_rain_hr.yaml;    SEQ_OUT=runs/cs_idd_bdd_rain_hr   # 1024x2048, 30 ep/stage
        SEQ_ROOTS=(--set "domains.acdc_rain.root=$DATA/ACDC"); SEQ_TEACHERS=(cityscapes idd bdd100k acdc_rain)
        TDIR=$SEQ_OUT/$STAMP/teachers ;;   # fresh teachers for every launch
  3)    SEQ_CFG=configs/driving_dil_strong.yaml;    SEQ_OUT=runs/driving_dil_strong; SEQ_ROOTS=()
        SEQ_TEACHERS=(cityscapes bdd100k idd) ;;
  rain) SEQ_CFG=configs/driving_dil_acdc_rain.yaml; SEQ_OUT=runs/driving_dil_acdc_rain
        SEQ_ROOTS=(--set "domains.acdc_rain.root=$DATA/ACDC"); SEQ_TEACHERS=(cityscapes bdd100k idd acdc_rain) ;;
  all)  SEQ_CFG=configs/driving_dil_acdc.yaml;      SEQ_OUT=runs/driving_dil_acdc
        SEQ_ROOTS=(--set "domains.acdc_rain.root=$DATA/ACDC" --set "domains.acdc_night.root=$DATA/ACDC")
        SEQ_TEACHERS=(cityscapes bdd100k idd acdc_rain acdc_night) ;;
  *) echo "SEQ must be main, hr, hr15, all, rain or 3"; exit 1 ;;
esac
TEACHERS=(--set "teachers.dir=$TDIR")
if [ "$SEQ" = main ] || [ "$SEQ" = hr ] || [ "$SEQ" = hr15 ]; then SW=$SEQ_OUT/$STAMP; else SW=$SEQ_OUT/ablations_$STAMP; fi
mkdir -p logs

# Baselines + leave-one-out presets of scripts/run_ablations.py, half per GPU.
SWEEP_A=(kl_only se2d finetune_supervised no_teacher_echo no_old_student_kd no_bn_prototypes goated_full)
SWEEP_B=(self_distillation dose_style no_exemplar_buffer no_stats_aware_prototypes no_auto_domain_routing
         no_entropy_gated_fusion no_exemplar_replay)
# Experiments that also get the inference-based research figures (confusion, t-SNE, predictions).
FULL_FIGURES=(goated_full no_exemplar_replay)
if [ "$SEQ" = hr ] || [ "$SEQ" = hr15 ]; then   # main experiments only: the method + 3 baselines (heavy + light run per GPU)
  SWEEP_A=(goated_full finetune_supervised); SWEEP_B=(se2d dose_style); FULL_FIGURES=(goated_full)
fi

bg() {  # bg <name> <cmd...>: run any command with nohup, time-stamped log + pid file
  local name=$1; shift
  # setsid: own session, no terminal, so closing VS Code / SSH can never signal the job
  nohup setsid "$@" > "logs/${STAMP}_$name.log" 2>&1 < /dev/null &
  echo $! > "logs/$name.pid"
  ln -sfn "${STAMP}_$name.log" "logs/$name.log"
  echo "started $name (pid $!) -> logs/${STAMP}_$name.log"
}

wait_then() {  # wait_then <job-glob> <dgx.sh mode>: start <mode> once every <job-glob> job has ended
  bg "waiter_$2" bash -c "while (for f in logs/$1.pid; do kill -0 \"\$(cat \"\$f\")\" 2>/dev/null && exit 0; done; exit 1); do sleep 60; done; STAMP=$STAMP SEQ=$SEQ GPUS='$GPUS' bash scripts/dgx.sh $2"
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

missing_teachers() {  # print the teachers of the given names that have no checkpoint yet
  local t
  for t in "$@"; do [ -f "$TDIR/$t.pt" ] || echo "$t"; done
}

teachers_ready() {  # teachers_ready [names...]: default = the three of `distill`
  [ $# -gt 0 ] || set -- cityscapes bdd100k idd
  [ -z "$(missing_teachers "$@")" ]
}

if [ "${1:-}" = teachers ] || [ "${1:-}" = distill ]; then   # these always use the shared teachers
  TDIR=runs/driving_dil_acdc/teachers; TEACHERS=(--set "teachers.dir=$TDIR")
fi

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
    # GPU A: cityscapes then bdd100k teachers. GPU B: idd teacher. Each run also checks the data.
    job teachers_cs_bdd "$GA" --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" --only teachers \
      --set "protocol.stages=[{name: cityscapes, teacher: cityscapes}, {name: bdd100k, teacher: bdd100k}]"
    job teachers_idd "$GB" --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" --only teachers \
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
    job distill_full "$GA" --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" \
      --set teachers.train=false --name full
    job distill_no_replay "$GB" --config configs/driving_dil_strong.yaml "${ROOTS[@]}" "${TEACHERS[@]}" \
      --set teachers.train=false --set components.exemplar_replay=false --name no_exemplar_replay
    ;;
  all|teachers_only)   # teachers_only: train the sequence's teachers and stop (no experiments)
    if running 'teachers_*' || { [ "$1" = all ] && { running 'sweep_*' || running 'waiter_sweep'; }; }; then
      echo "the full project is already running (bash scripts/dgx.sh status)"; exit 1
    fi
    echo "sequence: $SEQ_CFG | GPUs: $GA and $GB | stamp: $STAMP"
    mapfile -t todo < <(missing_teachers "${SEQ_TEACHERS[@]}")
    echo "teachers: $TDIR"
    if [ ${#todo[@]} -gt 0 ]; then
      # Train the missing teachers first: alternate them over the two GPUs, one after another per GPU.
      ta=() tb=()
      for i in "${!todo[@]}"; do
        t=${todo[$i]}
        if [ $((i % 2)) -eq 0 ]; then ta+=("{name: $t, teacher: $t}"); else tb+=("{name: $t, teacher: $t}"); fi
      done
      for side in a b; do
        if [ $side = a ]; then g=$GA; list=$(IFS=,; echo "${ta[*]}"); else g=$GB; list=$(IFS=,; echo "${tb[*]}"); fi
        [ -n "$list" ] || continue
        job "teachers_gpu_$side" "$g" --config "$SEQ_CFG" "${ROOTS[@]}" "${SEQ_ROOTS[@]}" "${TEACHERS[@]}" --only teachers \
          --set "protocol.stages=[$list]" --set "output_dir=$SW/teacher_runs"
      done
      if [ "$1" = teachers_only ]; then
        echo "training teachers (${todo[*]}) -> $TDIR; experiments are NOT started (stamp $STAMP)"
        exit 0
      fi
      wait_then 'teachers_*' sweep
      echo "training missing teachers (${todo[*]}) first; the experiments start by themselves after that"
      exit 0
    fi
    [ "$1" = teachers_only ] && { echo "all teachers of $TDIR already exist"; exit 0; }
    exec bash "$0" sweep
    ;;
  sweep)  # used by `all`
    if ! teachers_ready "${SEQ_TEACHERS[@]}"; then
      echo "teacher checkpoints missing: $(missing_teachers "${SEQ_TEACHERS[@]}" | tr '\n' ' ')- check logs/teachers_*.log"; exit 1
    fi
    mkdir -p "$SW"
    common=(--config "$SEQ_CFG" "${ROOTS[@]}" "${SEQ_ROOTS[@]}" "${TEACHERS[@]}" --set teachers.train=false --into "$SW")
    echo "full project -> $SW"
    # Older sequences: reuse finished `distill` runs (same config, data and teachers). Never for main.
    [ "$SEQ" = main ] || [ "$SEQ" = hr ] || [ "$SEQ" = hr15 ] || for pair in "full:goated_full" "no_exemplar_replay:no_exemplar_replay"; do
      src=$(ls -d "$SEQ_OUT"/goated_full/*_"${pair%%:*}" 2>/dev/null | sort | tail -n 1 || true)
      if [ -n "$src" ] && [ -f "$src/results.json" ] && [ ! -e "$SW/${pair##*:}" ]; then
        cp -r "$src" "$SW/${pair##*:}"; echo "reusing finished run $src as ${pair##*:}"
      fi
    done
    echo "GPU $GA: ${SWEEP_A[*]}"
    bg sweep_gpu_a "$PY" -u scripts/run_ablations.py "${common[@]}" --set "gpu.id=$GA" --only "${SWEEP_A[@]}"
    echo "GPU $GB: ${SWEEP_B[*]}"
    bg sweep_gpu_b "$PY" -u scripts/run_ablations.py "${common[@]}" --set "gpu.id=$GB" --only "${SWEEP_B[@]}"
    wait_then 'sweep_gpu*' report
    ;;
  report)  # used by `all` (or by hand: STAMP=<stamp> bash scripts/dgx.sh report): table + all graphs
    "$PY" scripts/run_ablations.py --config "$SEQ_CFG" "${ROOTS[@]}" "${SEQ_ROOTS[@]}" "${TEACHERS[@]}" \
      --set teachers.train=false --set "gpu.id=$GA" --into "$SW" --only "${SWEEP_A[@]}" "${SWEEP_B[@]}"
    echo "table: $SW/ablation_table.md"
    "$PY" scripts/compare_runs.py --sweep "$SW" || echo "[report] comparison graphs failed"
    for d in "$SW"/*/; do
      n=$(basename "$d")
      [ -f "$d/results.json" ] || continue
      if printf '%s\n' "${FULL_FIGURES[@]}" | grep -qx "$n"; then
        echo "[figures] $n (curves + inference figures)"
        CUDA_VISIBLE_DEVICES=$GA "$PY" scripts/visualize.py --run "$d" || echo "[figures] $n failed"
      else
        echo "[figures] $n (curves)"
        CUDA_VISIBLE_DEVICES=$GA "$PY" scripts/visualize.py --run "$d" --no-inference || echo "[figures] $n failed"
      fi
    done
    echo "[report] done: $SW"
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
