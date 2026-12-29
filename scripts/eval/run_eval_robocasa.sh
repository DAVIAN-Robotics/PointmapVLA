#!/usr/bin/env bash
# RoboCasa Kitchen 24-task evaluation on one node (no scheduler needed).
#
# Starts PAIRS policy servers per GPU, each paired with a simulator client that
# works through its share of the task list sequentially, then runs the aggregator.
# Existing result JSONs are skipped, so re-running resumes.
#
# Required:
#   CKPT         run directory, checkpoint file, or Hugging Face repo id
# Optional (default in parentheses):
#   OUT          results root            (results/robocasa) -> <OUT>/eval_json/<Task>.json
#   GPUS         comma-separated GPU ids (CUDA_VISIBLE_DEVICES, else 0)
#   PAIRS        server/client pairs per GPU (2)
#   K            parallel envs per client (2)
#   EPS          episodes per task (50)
#   TASKS        space-separated subset of the 24 tasks (all)
#   SEED         environment seed, episode i uses SEED*100000+i (42)
#   POLICY_SEED  seed of the policy's sampling noise (0)
#   N_ACT        action steps executed per query (16)
#   MAX_STEPS    max env steps per episode (720)
#   SERVER_ENV   conda env with the training/serving stack (pointmapvla)
#   SIM_ENV      conda env with RoboCasa (robocasa_kitchen)
#   PORT_BASE    first websocket port (20000)
#
# Example: CKPT=DAVIAN-Robotics/PointmapVLA-RoboCasa GPUS=0,1 scripts/eval/run_eval_robocasa.sh
# No `-u`: the activation scripts of some conda packages (cuda-nvcc, gcc) read unset variables.
set -eo pipefail
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then sed -n '2,25p' "$0"; exit 0; fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT=${CKPT:?set CKPT=<run dir | checkpoint file | HF repo id>}
OUT=${OUT:-$REPO/results/robocasa}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
PAIRS=${PAIRS:-2}; K=${K:-2}; EPS=${EPS:-50}
SEED=${SEED:-42}; POLICY_SEED=${POLICY_SEED:-0}; N_ACT=${N_ACT:-16}; MAX_STEPS=${MAX_STEPS:-720}
SERVER_ENV=${SERVER_ENV:-pointmapvla}; SIM_ENV=${SIM_ENV:-robocasa_kitchen}
PORT_BASE=${PORT_BASE:-20000}
# A task subset cannot produce the full 24-task number; let the aggregator print partial rates.
PARTIAL_FLAG=${TASKS:+--allow-partial}
TASKS=${TASKS:-"PnPMicrowaveToCounter PnPCounterToMicrowave TurnOffStove CoffeeSetupMug
PnPCabToCounter PnPCounterToCab PnPCounterToSink PnPCounterToStove PnPStoveToCounter
PnPSinkToCounter OpenDoubleDoor TurnOnMicrowave CoffeeServeMug OpenSingleDoor TurnOnStove
TurnSinkSpout OpenDrawer TurnOffSinkFaucet CoffeePressButton CloseDoubleDoor TurnOnSinkFaucet
TurnOffMicrowave CloseSingleDoor CloseDrawer"}

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1
# shellcheck disable=SC1091
source "${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
LOGD="$OUT/logs"; mkdir -p "$LOGD"
# A run directory means its newest step; fix the file now so that a re-run cannot mix two steps.
if [[ -d "$CKPT" ]]; then
  CKPT="$(ls -v "$CKPT"/checkpoints/steps_*_model.safetensors 2>/dev/null | tail -1 || echo "$CKPT")"
fi
# Finished results are reused on a re-run, so other settings need another OUT.
SETTINGS="CKPT=$CKPT SEED=$SEED POLICY_SEED=$POLICY_SEED K=$K EPS=$EPS N_ACT=$N_ACT MAX_STEPS=$MAX_STEPS"
HELD="$(cat "$OUT/settings.txt" 2>/dev/null || echo "unknown settings (no settings.txt)")"
if [[ "$HELD" != "$SETTINGS" ]] && compgen -G "$OUT/eval_json/*.json" >/dev/null; then
  echo "$OUT already holds results for: $HELD"
  echo "Set a different OUT for: $SETTINGS"; exit 2
fi
echo "$SETTINGS" > "$OUT/settings.txt"
# Tasks are distributed round-robin over all workers.
read -r -d '' -a ITEMS <<< "$TASKS" || true
NWORKERS=$(( ${#GPU_LIST[@]} * PAIRS ))
echo "[robocasa] ckpt=$CKPT gpus=$GPUS pairs=$PAIRS K=$K eps=$EPS policy_seed=$POLICY_SEED tasks=${#ITEMS[@]} out=$OUT"

worker() {
  local gpu=$1 pair=$2 wid=$3
  local port=$(( PORT_BASE + gpu * 16 + pair ))
  local srv_log="$LOGD/server_gpu${gpu}_p${pair}.log"
  local todo=()
  for ((i = wid; i < ${#ITEMS[@]}; i += NWORKERS)); do
    [[ -f "$OUT/eval_json/${ITEMS[$i]}.json" ]] && continue
    todo+=("${ITEMS[$i]}")
  done
  if [[ ${#todo[@]} -eq 0 ]]; then echo "[w$wid] nothing to do"; return 0; fi

  conda activate "$SERVER_ENV"
  # Truncate first: on a resumed run the readiness grep below could otherwise see the
  # previous run's "listening on" line before the background redirect truncates the file.
  : > "$srv_log"
  # Many servers in one node: cap the CPU threads of each (loading and inference are GPU-bound).
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python deployment/model_server/server_policy.py --ckpt "$CKPT" --port "$port" --use_bf16 >> "$srv_log" 2>&1 &
  local srv=$!
  # However this worker ends, its server ends too. From here on use `exit`: with an EXIT trap,
  # bash 5.1 drops the status of `return`.
  trap "kill $srv 2>/dev/null || true" EXIT
  for _ in $(seq 1 360); do
    grep -q 'listening on' "$srv_log" && break
    kill -0 $srv 2>/dev/null || { echo "[w$wid] server died"; tail -20 "$srv_log"; exit 2; }
    sleep 5
  done
  grep -q 'listening on' "$srv_log" || { echo "[w$wid] server not ready after 30 min"; exit 2; }
  conda deactivate; conda activate "$SIM_ENV"
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$gpu
  # The simulator renders on MUJOCO_EGL_DEVICE_ID; robosuite rejects an id outside CUDA_VISIBLE_DEVICES.
  unset CUDA_VISIBLE_DEVICES
  local rc=0
  for task in "${todo[@]}"; do
    local t0=$SECONDS
    python -m examples.simBenchmarks.Robocasa_kitchen.eval_files.simulation_env \
      --args.port "$port" --args.env-name "$task" --args.n-episodes "$EPS" --args.n-envs "$K" \
      --args.max-episode-steps "$MAX_STEPS" --args.n-action-steps "$N_ACT" --args.seed "$SEED" \
      --args.policy-seed "$POLICY_SEED" --args.result-dir "$OUT/eval_json" \
      > "$LOGD/client_${task}.log" 2>&1 \
      && echo "[w$wid] $task done in $((SECONDS - t0))s" \
      || { echo "[w$wid] FAIL $task (see $LOGD/client_${task}.log)"; rc=1; }
    kill -0 $srv 2>/dev/null || { echo "[w$wid] server gone"; rc=2; break; }
  done
  exit $rc
}

# Ctrl-C or a Slurm time limit: stop the servers and clients too, or they keep the GPU and port.
# Signal first, print second: with the output piped to `tee`, printing can fail.
trap 'trap "" TERM; kill 0; echo "interrupted; servers and clients stopped"; exit 130' INT TERM HUP
rm -f "$LOGD"/worker_*.log   # an earlier run may have used more workers
pids=(); wid=0
for gpu in "${GPU_LIST[@]}"; do
  for ((p = 0; p < PAIRS; p++)); do
    worker "$gpu" "$p" "$wid" > "$LOGD/worker_${wid}.log" 2>&1 &
    pids+=($!); wid=$((wid + 1)); sleep 3  # stagger checkpoint reads
  done
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
cat "$LOGD"/worker_*.log

conda activate "$SERVER_ENV"
python examples/simBenchmarks/aggregate_eval_results.py robocasa "$OUT" --episodes "$EPS" --out "$OUT/summary.json" ${PARTIAL_FLAG:-} || rc=1
exit $rc
