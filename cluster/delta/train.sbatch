#!/bin/bash
# One SUNDIAL Flow-GRPO run on one Delta GPU, with SSIS served on the same GPU (no Modal).
#
#   NAME=pairs_v1 KIND=pairs sbatch -A <account> cluster/delta/train.sbatch            # the matched-pair test
#   NAME=memtest KIND=overfit EPOCHS=2 EVAL_FREQ=1 sbatch -A <account> --time=01:00:00 \
#     --partition=gpuA40x4-interactive,gpuA100x4-interactive,gpuA40x4,gpuA100x4 cluster/delta/train.sbatch
#   NAME=main_v1 KIND=full CONFIG=sundial_sd3_1gpu EPOCHS=200 EVAL_FREQ=8 sbatch -A <account> --time=24:00:00 ...
#   NAME=rlsft_v3 KIND=full CONFIG=sundial_sd3_rlsft INIT_LORA=$SUNDIAL_WORK/sft/sft_v2_step600 EPOCHS=150 ...
#
# KIND = prompt set (sundial/train/datasets.py: full, smoke, check, overfit); CONFIG = sundial/train/config.py.
# INIT_LORA = an SFT LoRA folder (adapter_model.safetensors + adapter_config.json) to start RL from; it is merged
# into the model and becomes the KL anchor (sundial/train/run_flow_grpo.py).
# Output: $SUNDIAL_WORK/runs/$NAME/ in the same layout as runs/<name>/ on the laptop (training logs,
# eval/step_*/ with images and scores, checkpoints/), plus job logs: ssis_server.log, gpu.csv.
# The run stops itself after its last evaluation; --time is the hard cap.
#SBATCH --job-name=sundial
# partitions: starts on whichever frees up first. CPUs and memory are billed too; the GPU does the work.
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=sundial-%x-%j.out
set -euo pipefail
source "${SUNDIAL_WORK:?export SUNDIAL_WORK before sbatch}/delta_env.sh"
NAME="${NAME:?set NAME=<run name>}"
KIND="${KIND:-overfit}"
CONFIG="${CONFIG:-sundial_sd3_overfit}"
WEIGHTS="${WEIGHTS:-}"
if [ -z "$WEIGHTS" ]; then WEIGHTS='{}'; fi   # RewardConfig overrides as JSON, e.g. WEIGHTS='{"gamma": 0}'
RUN="$SUNDIAL_WORK/runs/$NAME"
if [ -e "$RUN/metrics.jsonl" ]; then echo "$RUN already has a run in it; pick another NAME"; exit 1; fi
mkdir -p "$RUN"
cd "$SUNDIAL_REPO"
export PYTHONPATH="$SUNDIAL_REPO"

# ------------------------------------------------------------------ record what ran
{ echo "job ${SLURM_JOB_ID:-$$} on $(hostname), $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  echo "NAME=$NAME KIND=$KIND CONFIG=$CONFIG EPOCHS=${EPOCHS:-default} EVAL_FREQ=${EVAL_FREQ:-default} WEIGHTS=$WEIGHTS"
  git -C "$SUNDIAL_REPO" rev-parse HEAD 2>/dev/null || echo "(no git)"; } > "$RUN/job.txt"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 60 > "$RUN/gpu.csv" &
SMI=$!

# ------------------------------------------------------------------ SSIS server on this GPU
PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))
"$SSIS_ENV/bin/python" sundial/verifier/ssis_server.py --ssis-root "$SSIS_ROOT" --port "$PORT" > "$RUN/ssis_server.log" 2>&1 &
SPID=$!
trap 'kill $SPID $SMI 2>/dev/null || true' EXIT
for i in $(seq 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "SSIS server died:"; tail -20 "$RUN/ssis_server.log"; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "SSIS server not ready after 10 min"; exit 1; }

# ------------------------------------------------------------------ prompts + training
"$TRAIN_ENV/bin/python" -m sundial.train.datasets "$KIND" "$RUN/dataset"
cp "$RUN/dataset/train_metadata.jsonl" "$RUN/train_prompts.jsonl"
cp "$RUN/dataset/test_metadata.jsonl" "$RUN/test_prompts.jsonl"
export SUNDIAL_SSIS_URL="http://127.0.0.1:$PORT" SUNDIAL_DATASET="$RUN/dataset" SUNDIAL_OUT="$RUN" \
       SUNDIAL_EVAL_DIR="$RUN/eval" SUNDIAL_METRICS="$RUN/metrics.jsonl" SUNDIAL_TRAIN_LOG="$RUN/train_rewards.jsonl" \
       SUNDIAL_PICKSCORE_NORM="$SUNDIAL_REPO/data/reward/pickscore_norm.json" SUNDIAL_WEIGHTS="$WEIGHTS"
[ -n "${EPOCHS:-}" ] && export SUNDIAL_EPOCHS="$EPOCHS"
[ -n "${EVAL_FREQ:-}" ] && export SUNDIAL_EVAL_FREQ="$EVAL_FREQ"
[ -n "${SAVE_FREQ:-}" ] && export SUNDIAL_SAVE_FREQ="$SAVE_FREQ"
if [ -n "${INIT_LORA:-}" ]; then
  [ -f "$INIT_LORA/adapter_model.safetensors" ] || { echo "INIT_LORA=$INIT_LORA has no adapter_model.safetensors"; exit 1; }
  export SUNDIAL_INIT_LORA="$INIT_LORA"
  echo "INIT_LORA=$INIT_LORA" >> "$RUN/job.txt"
fi
cd third_party/flow_grpo
# less memory fragmentation on 48 GB GPUs; set only here: the SSIS server's older torch (2.0.1) rejects this option
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$TRAIN_ENV/bin/accelerate" launch --config_file scripts/accelerate_configs/multi_gpu.yaml --num_processes=1 \
  --main_process_port $((PORT + 1)) "$SUNDIAL_REPO/sundial/train/run_flow_grpo.py" \
  --config="$SUNDIAL_REPO/sundial/train/config.py:$CONFIG" || echo "training exited with an error (see above)"

# ------------------------------------------------------------------ score every evaluation (same rule as the baselines)
cd "$SUNDIAL_REPO"
if [ -d "$RUN/eval" ]; then
  "$TRAIN_ENV/bin/python" scripts/evaluation/evaluate_run.py --results "$RUN/eval" --run $(ls "$RUN/eval")
fi
echo "run folder: $RUN"
