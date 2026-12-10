#!/bin/bash
# Final experiments, run back to back on one GPU machine so it never sits idle or has to be restarted:
#   1. test set (960 prompts x seeds 1000, 1001): untrained, SFT, and SFT + RL step 300 (run rlsft_v3)
#   2. RL only: 300 steps from the untrained model, same settings as rlsft_v3; validation every 60 steps
#   3. R_pref ablation: SFT + RL with gamma = 0 (no PickScore term), 300 steps; validation every 60 steps
# A step that fails is reported and the chain goes on. Start it with
#   bash ~/sundial/cluster/aws/run.sh chain        (MAX_HOURS 40 by default for this step; the machine stops after)
# SFT = the SFT LoRA folder (default ~/work/sft/sft_v2_step600). Checkpoints every 10 epochs (20 steps).
# STEPS = which parts to run (default "1 2 3"); e.g. STEPS=2 runs only RL only (train, validation, test set).
set -uo pipefail
SFT="${SFT:-$HOME/work/sft/sft_v2_step600}"
D="${CHAIN_SCRIPTS:-$HOME/sundial/cluster/delta}"
unset NAME KIND CONFIG INIT_LORA WEIGHTS EPOCHS EVAL_FREQ SAVE_FREQ MODELS EVAL_EVERY SPLIT
[ -f "$SFT/adapter_model.safetensors" ] || { echo "no SFT LoRA in $SFT"; exit 1; }
STEPS=" ${STEPS:-1 2 3} "
on() { [[ "$STEPS" == *" $1 "* ]]; }
echo "running parts:$STEPS"

step() {   # step <title> <command...>: run, log start/end and exit code, never stop the chain
  local title="$1"; shift
  echo "=== $(date -u +%F' '%T) START: $title"
  "$@"
  local rc=$?
  echo "=== $(date -u +%F' '%T) END: $title (exit code $rc)"
}

on 1 && step "1. test set: base, sft, rl_300 of rlsft_v3" \
  env NAME=rlsft_v3 INIT_LORA="$SFT" MODELS="base sft rl_300" SPLIT=test bash "$D/eval.sh"

on 2 && step "2a. train RL only (from the untrained model)" \
  env NAME=rl_only_v1 KIND=full CONFIG=sundial_sd3_rlsft EPOCHS=150 SAVE_FREQ=10 bash "$D/train.sbatch"
on 2 && step "2b. validate RL only" \
  env NAME=rl_only_v1 MODELS=rl EVAL_EVERY=60 bash "$D/eval.sh"
on 2 && step "2c. test set: RL only, last checkpoint (step 300)" \
  env NAME=rl_only_v1 MODELS=rl_300 SPLIT=test bash "$D/eval.sh"

on 3 && step "3a. train SFT + RL without R_pref (gamma = 0)" \
  env NAME=rlsft_nopref_v1 KIND=full CONFIG=sundial_sd3_rlsft INIT_LORA="$SFT" WEIGHTS='{"gamma": 0}' \
      EPOCHS=150 SAVE_FREQ=10 bash "$D/train.sbatch"
on 3 && step "3b. validate SFT + RL without R_pref" \
  env NAME=rlsft_nopref_v1 INIT_LORA="$SFT" MODELS=rl EVAL_EVERY=60 bash "$D/eval.sh"

echo "=== $(date -u +%F' '%T) chain finished"
