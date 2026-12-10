#!/bin/bash
# Validation evaluation of an RL run on this machine's GPU (AWS, or a Delta job), with SSIS served locally.
# Same prompts, seeds, sampler and scoring as every earlier evaluation (sundial/train/val_eval.py).
#
#   NAME=rlsft_v3 INIT_LORA=$SUNDIAL_WORK/sft/sft_v2_step600 bash cluster/delta/eval.sh
#
# Evaluates: the untrained model ("base"), the SFT model ("sft", if INIT_LORA is set) and every checkpoint in
# $SUNDIAL_WORK/runs/$NAME/checkpoints/ ("rl_<step>"), on the 192 + 48 validation prompts, with PickScore.
# Output: $SUNDIAL_WORK/runs/$NAME/val/. Re-running skips models already done. ~10 min per model on one GPU.
# MODELS="base sft" limits which of base / sft / rl_* to run (default: all; "rl" = all checkpoints).
# EVAL_EVERY=60 evaluates only checkpoints whose step is a multiple of 60, plus the last one (default: all).
# SPLIT=test evaluates the 960 test prompts x seeds 1000, 1001 instead (output $RUN/test/; ~1.5 h per model).
#SBATCH --job-name=sundial-eval
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=sundial-eval-%j.out
set -euo pipefail
source "${SUNDIAL_WORK:?export SUNDIAL_WORK first}/delta_env.sh"
NAME="${NAME:?set NAME=<run name>}"
RUN="$SUNDIAL_WORK/runs/$NAME"
cd "$SUNDIAL_REPO"
export PYTHONPATH="$SUNDIAL_REPO:$SUNDIAL_REPO/third_party/flow_grpo"

PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))
"$SSIS_ENV/bin/python" sundial/verifier/ssis_server.py --ssis-root "$SSIS_ROOT" --port "$PORT" > "$RUN/ssis_server_eval.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true' EXIT
for i in $(seq 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "SSIS server died:"; tail -20 "$RUN/ssis_server_eval.log"; exit 1; }
  sleep 5
done
export SUNDIAL_SSIS_URL="http://127.0.0.1:$PORT"

ARGS=()
want() { [ -z "${MODELS:-}" ] || [[ " $MODELS " == *" $1 "* ]] || [[ "$1" == rl_* && " $MODELS " == *" rl "* ]]; }
want base && ARGS+=(--model base)
if [ -n "${INIT_LORA:-}" ]; then
  want sft && ARGS+=(--model "sft=$INIT_LORA")
fi
CKS=$(ls -d "$RUN"/checkpoints/checkpoint-* 2>/dev/null | sort -V || true)
LAST="$(echo "$CKS" | tail -1)"; LAST="${LAST##*-}"
for ck in $CKS; do
  step="${ck##*-}"
  if [ -n "${EVAL_EVERY:-}" ] && [ $((step % EVAL_EVERY)) -ne 0 ] && [ "$step" != "$LAST" ]; then continue; fi
  if want "rl_$step"; then
    if [ -n "${INIT_LORA:-}" ]; then ARGS+=(--model "rl_$step=$INIT_LORA+$ck/lora"); else ARGS+=(--model "rl_$step=+$ck/lora"); fi
  fi
done
echo "evaluating: ${ARGS[*]}"
# expandable segments: less fragmentation; only for this process (the SSIS server's torch 2.0.1 rejects it)
SPLIT="${SPLIT:-val}"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$TRAIN_ENV/bin/python" scripts/train/eval_val.py --out "$RUN/$SPLIT" \
  --split "$SPLIT" --skip-existing "${ARGS[@]}"
echo "done: $RUN/$SPLIT (on your own computer: sync.sh down $NAME, then"
echo "  python scripts/train/compare_models.py --name $NAME/$SPLIT --models base sft rl_...)"
