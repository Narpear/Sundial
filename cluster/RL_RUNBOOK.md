# Runbook: Flow-GRPO on top of an SFT LoRA

How to run SUNDIAL's RL stage (Flow-GRPO with the SUNDIAL reward) starting from an SFT checkpoint, and evaluate it.
The same scripts work on AWS (`cluster/aws/`), on NCSA Delta (`cluster/delta/`), and on Modal
(`sundial/train/modal_train.py`).

**What a run does:**
- **Start:** RL begins from the SFT model. The SFT LoRA is merged into the transformer and becomes the KL anchor
  (`SUNDIAL_INIT_LORA` in `sundial/train/run_flow_grpo.py`).
- **Reward:** R_dir + gate + R_cons (v3) + R_pref, defaults in `sundial/reward/config.py`. Overrides go in `WEIGHTS`
  as JSON, e.g. `WEIGHTS='{"gamma": 0}'` for an R_pref ablation.
- **Settings:** Flow-GRPO's single-GPU SD3.5-M settings (config `sundial_sd3_rlsft`). LoRA rank 32, learning rate 3e-4,
  KL 0.04, groups of 8 images, no EMA.
- **Epochs:** 1 epoch = 8 random prompts × 8 images = 2 optimizer steps.
- **Checkpoints:** one every `SAVE_FREQ` epochs.
- **Evaluation:** `cluster/delta/eval.sh` evaluates the untrained model, the SFT model and every checkpoint on the
  240 validation prompts (192 with a direction, 48 without), with fixed seeds and PickScore
  (`sundial/train/val_eval.py`). Because the seeds are fixed, results from different runs and machines are paired
  prompt by prompt.

## 1. The SFT checkpoint

An SFT checkpoint is a PEFT LoRA folder containing `adapter_model.safetensors` and `adapter_config.json`. It must use the
same LoRA layout as Flow-GRPO: rank 32, alpha 64, targets `attn.to_q/k/v`, `attn.to_out.0`, `attn.add_q/k/v_proj` and
`attn.to_add_out`.

Copy it to the training machine, for example:

```
ssh <machine> mkdir -p work/sft/<sft name>
scp <local folder>/adapter_* <machine>:work/sft/<sft name>/
```

## 2. Smoke run first (about 30-45 min on one L40S)

The smoke run checks three things before a long run:
- that training starts from the SFT model;
- that memory fits;
- how fast training goes.

```
NAME=rlsft_smoke KIND=check CONFIG=sundial_sd3_rlsft INIT_LORA=~/work/sft/<sft name> \
  EPOCHS=2 SAVE_FREQ=2 MODELS="sft rl" MAX_HOURS=2 bash ~/sundial/cluster/aws/run.sh rl
```

On Delta, use the same variables with `sbatch -A <account> cluster/delta/train.sbatch`, then run `cluster/delta/eval.sh`.

Check:
- `grep "merged SFT" <log>`: the run started from the SFT model.
- `runs/<name>/gpu.csv`: the peak GPU memory.
- The minutes per epoch: `python3 scripts/train/live.py <name>` shows them.
- `runs/<name>/val/sft`: should match the SFT model's own evaluation. Small differences between GPU types are normal.

## 3. The main run

```
NAME=<run name> KIND=full CONFIG=sundial_sd3_rlsft INIT_LORA=~/work/sft/<sft name> \
  EPOCHS=150 SAVE_FREQ=25 MAX_HOURS=18 bash ~/sundial/cluster/aws/run.sh rl
```

- **`KIND=full`:** prompts are drawn from all 3,000 training prompts. 150 epochs = 300 steps, which sees about 1,000
  distinct prompts.
- **Order:** training, then the evaluation of base, SFT and every checkpoint. On AWS, the machine then stops itself.
- **Time:** on one L40S (48 GB), about 4 min per epoch, so 150 epochs take about 10-11 h, plus about 1.5 h of
  evaluation. On an A100-80GB, about 2.5 min per epoch.
- **Set `MAX_HOURS`** from the smoke run's speed, with some margin.

**Following a run** (on the training machine; Ctrl+C stops watching only):
```
python3 ~/sundial/scripts/train/live.py <run name>                  # one line per optimizer step
tail -f <log> | stdbuf -oL tr "\r" "\n" | grep --line-buffered -vE "Timestep:|^\s*$"   # raw log, line by line
```

## 4. Results

```
DELTA=<machine> SUNDIAL_WORK_REMOTE=<remote work dir> bash cluster/delta/sync.sh down <run name>
python scripts/train/compare_models.py --name <run name>/val --models base sft rl_50 rl_100 rl_150 rl_200 rl_250 rl_300
python scripts/train/sft_val.py --name <run name>/val --before sft --after rl_300
```

- **`compare_models.py`** writes the comparison plots to `runs/<run name>/val/plots/`.
- **`sft_val.py`** gives the paired test between two models: same prompts and seeds, with PickScore.
- **To re-run or extend the evaluation,** use `NAME=<run name> INIT_LORA=... bash cluster/delta/eval.sh` (or
  `run.sh eval` on AWS). Models already evaluated are skipped.

**Logged per run (`runs/<name>/`):**
- **`metrics.jsonl`:** per-step training metrics, timestamped: KL, policy loss, clip fraction, reward spread.
- **`train_rewards.jsonl`:** every training image's prompt, raw SSIS detections and reward components.
- **`gpu.csv`:** GPU memory and utilization every minute.
- **`checkpoints/`:** the saved checkpoints.
- **`val/`:** the evaluations.

Note: Flow-GRPO's logged `reward_r_dir` average counts the "not applicable" value of prompts without a direction (−10).
For R_dir plots, use `train_rewards.jsonl`, as `scripts/train/plot_run.py` and `live.py` do.

## Modal

```
modal deploy sundial/verifier/modal_ssis.py        # once per account (SSIS service; checkpoint in volume sundial-verifier)
SUNDIAL_HF_SECRET=<name of your Modal Hugging Face secret> \
  modal run --detach sundial/train/modal_train.py --step rlsft --name <run name> --init-lora <sft name> --data full
```

- **The SFT LoRA** must be on the `sundial-train` volume at `<sft name>/lora/`.
- **Defaults:** 40 epochs (80 steps), with a checkpoint every 20 epochs. Our runs used `--epochs 150 --save-freq 25`
  (300 steps). Reward ablations: `--weights '{"gamma": 0}'` (no R_pref), and so on.
- **Stopping and continuing:** every `--save-freq` epochs the full training state is saved. With `--max-minutes` the run
  stops after a save; `--step resume --name <run name>` continues it, on this account or another one
  (`scripts/train/move_run.py`).
- **The VLM-judge reward:** `sundial/train/modal_train_vlm.py`, same settings and the same save / resume (see its
  docstring). Qwen2.5-VL runs on the training GPU; SSIS is not used during the run.
- **Evaluate the checkpoints** with `scripts/train/eval_val.py` on any GPU machine, or on Modal with
  `sundial/train/modal_eval_test.py` (test set by default). Both write the layout of
  `scripts/evaluation/BUNDLE_README.md`.

## If something goes wrong

- **Out of GPU memory.** `run_flow_grpo.py` already decodes images one at a time (VAE slicing) and uses gradient
  checkpointing; both are needed on 48 GB GPUs. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set for the
  training process only, because the SSIS server's torch 2.0.1 rejects that option.
- **The SSIS server dies:** look in `runs/<name>/ssis_server.log`.
- **The run stops early:** checkpoints and logs written so far are kept, and `eval.sh` evaluates whatever checkpoints
  exist.
