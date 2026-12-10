#!/bin/bash
# Run a SUNDIAL step on an AWS GPU machine (one g6e.2xlarge: 1x L40S 48 GB) in the background, so you can
# close SSH, then STOP the machine so it can't sit idle using credits. Reuses the Delta scripts, which run
# fine without Slurm. Steps, in order (see cluster/aws/README.md):
#
#   bash ~/sundial/cluster/aws/run.sh setup        # environments, sources, SSIS checkpoint (~40 min; stays on)
#   (you: huggingface-cli login, see README)
#   bash ~/sundial/cluster/aws/run.sh build        # models, compile SSIS, test everything -> "SETUP OK"; stops
#   NAME=pairs_v1 KIND=pairs bash ~/sundial/cluster/aws/run.sh train    # a run (same variables as Delta); stops
#   NAME=rlsft_v3 INIT_LORA=~/work/sft/sft_v2_step600 bash ~/sundial/cluster/aws/run.sh eval   # validation; stops
#   NAME=... KIND=full CONFIG=sundial_sd3_rlsft INIT_LORA=... EPOCHS=... bash .../run.sh rl   # train, then eval
#
# Log: ~/sundial-<step>-<time>.log (follow with: tail -f ~/sundial-*.log).
# MAX_HOURS (default 10) is a hard cap. KEEP_ON=1 leaves the machine running afterwards; otherwise it stops
# STOP_DELAY_MIN (default 2) minutes after the step (time to copy results first; `sudo shutdown -c` cancels).
set -euo pipefail
STEP="${1:?usage: run.sh setup | build | train | eval | rl | chain}"
export SUNDIAL_WORK="${SUNDIAL_WORK:-$HOME/work}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
D="$REPO/cluster/delta"
KEEP="${KEEP_ON:-0}"
case "$STEP" in
  setup) BODY="bash '$D/setup_login.sh'"; KEEP=1 ;;   # the HF login comes next, so don't stop
  build) BODY="bash '$D/download_models.sh' && bash '$D/setup_build.sbatch'" ;;
  train) : "${NAME:?set NAME=<run name>}"; BODY="cd '$REPO' && bash '$D/train.sbatch'" ;;
  eval)  : "${NAME:?set NAME=<run name>}"; BODY="cd '$REPO' && bash '$D/eval.sh'" ;;
  rl)    : "${NAME:?set NAME=<run name>}"; BODY="cd '$REPO' && bash '$D/train.sbatch' && bash '$D/eval.sh'" ;;
  chain) BODY="cd '$REPO' && bash '$REPO/cluster/aws/final_chain.sh'"; MAX_HOURS="${MAX_HOURS:-40}" ;;
  *) echo "usage: run.sh setup | build | train | eval | rl | chain"; exit 1 ;;
esac
mkdir -p "$SUNDIAL_WORK"
LOG="$HOME/sundial-$STEP-$(date +%m%d-%H%M).log"
JOB="$SUNDIAL_WORK/job-$STEP.sh"
{ echo "set -o pipefail"
  echo "export SUNDIAL_WORK='$SUNDIAL_WORK' NAME='${NAME:-}' KIND='${KIND:-}' CONFIG='${CONFIG:-}'"
  echo "export WEIGHTS='${WEIGHTS:-}' EPOCHS='${EPOCHS:-}' EVAL_FREQ='${EVAL_FREQ:-}' SAVE_FREQ='${SAVE_FREQ:-}'"
  echo "export INIT_LORA='${INIT_LORA:-}' MODELS='${MODELS:-}' EVAL_EVERY='${EVAL_EVERY:-}' SPLIT='${SPLIT:-}' STEPS='${STEPS:-}'"
  echo "for v in NAME KIND CONFIG WEIGHTS EPOCHS EVAL_FREQ SAVE_FREQ INIT_LORA MODELS EVAL_EVERY SPLIT STEPS; do [ -z \"\${!v}\" ] && unset \$v; done"
  echo "timeout ${MAX_HOURS:-10}h bash -c \"$BODY\"; echo \"=== finished: exit code \$?, \$(date)\""
  if [ "$KEEP" = 1 ]; then echo "echo 'machine left running'"
  else echo "sudo shutdown -h +${STOP_DELAY_MIN:-2} 'SUNDIAL step finished: stopping'"; fi
} > "$JOB"
nohup bash "$JOB" > "$LOG" 2>&1 &
echo "started in the background. Log: $LOG"
[ "$KEEP" = 1 ] && echo "the machine stays on afterwards" || echo "the machine stops itself 2 min after this ends (or after ${MAX_HOURS:-10} h)"
