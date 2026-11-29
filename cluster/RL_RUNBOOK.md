# Runbook: Flow-GRPO on top of the SFT checkpoint

From "a new SFT checkpoint arrived" to "RL results in the comparison table". AWS is the main path; Modal is the
fallback.

**What a run does:**
- **Start:** RL begins from the SFT model. The SFT LoRA is merged in and becomes the KL anchor.
- **Reward:** the standard one: R_dir + gate + R_cons + R_pref, defaults in `sundial/reward/config.py`.
- **Settings:** Flow-GRPO's single-GPU settings, with no EMA.
- **Checkpoints:** one every `SAVE_FREQ` epochs (1 epoch = 2 optimizer steps).
- **Evaluation:** every checkpoint is evaluated on the 192 + 48 validation prompts with fixed seeds, the same as all
  earlier results, plus PickScore.

## 0. When a checkpoint arrives

Unzip it so the adapter files sit in `runs/<sft name>/lora/`, for example `runs/sft_v2_step600/lora/`. That folder
must contain `adapter_model.safetensors` and `adapter_config.json`.

Already done for `sft_v2_step600`: locally, and on the Modal volume `sundial-train` as `sft_v2_step600/lora/`.

## A. AWS (main path)

### A1. Once: set up the machine

1. Follow `cluster/aws/README.md`: launch a g6e.2xlarge, `sync.sh up`, run `run.sh setup`, log in to Hugging Face,
   run `run.sh build`, and check for **SETUP OK**.
2. **Bring back any fixes from Delta first.** If ncsa_claude changed files to get SETUP OK on Delta, copy those changes
   to the laptop before running `sync.sh up`. Otherwise AWS will hit the same problems.

### A2. Copy the SFT checkpoint to the machine

```
ssh sundial-aws mkdir -p work/sft/sft_v2_step600
scp runs/sft_v2_step600/lora/adapter_* sundial-aws:work/sft/sft_v2_step600/
```

### A3. Smoke run first (about 30-45 min, about $1.50)

It checks that training starts from the SFT model and that memory fits the 48 GB L40S. It measures the speed. The
evaluation of the SFT model also reproduces Aryaman's numbers on AWS:

```
NAME=rlsft_smoke KIND=check CONFIG=sundial_sd3_rlsft INIT_LORA=~/work/sft/sft_v2_step600 \
  EPOCHS=2 SAVE_FREQ=2 MODELS="sft rl" MAX_HOURS=2 bash ~/sundial/cluster/aws/run.sh rl
```

Afterwards, check:
- `grep "merged SFT" ~/sundial-rl-*.log`: the run started from SFT.
- `runs/rlsft_smoke/gpu.csv`: the peak memory, which must stay well under 48 GB.
- The seconds per epoch in the log.
- `val/sft`: compare it with Aryaman's `eval_report.md`. Expect about 35% correct and 11% wrong. Small differences
  are fine, because the GPU type changes the exact images slightly.

If it runs out of memory, see "If something goes wrong" below.

### A4. The main run

```
NAME=rlsft_v3 KIND=full CONFIG=sundial_sd3_rlsft INIT_LORA=~/work/sft/sft_v2_step600 \
  EPOCHS=150 SAVE_FREQ=25 MAX_HOURS=16 bash ~/sundial/cluster/aws/run.sh rl
```

- **Size:** 150 epochs = 300 steps (decided 28 Nov). Each epoch draws 8 random prompts from all 3,000 training
  prompts, so about 1,000 distinct prompts are seen. Checkpoints at steps 50, 100, 150, 200, 250 and 300.
- **Order:** training runs first, then the evaluation of base, SFT and every checkpoint. After that the machine stops.
- **Time and cost:** set `MAX_HOURS` from the smoke run's speed. If an epoch takes about 4 min on the L40S, this is
  about 10 h of training plus about 1.5 h of evaluation (base, SFT and 6 checkpoints), roughly $25.
- **Step count:** our 27 Nov run gained most of its improvement within 80 steps. 300 steps with 6 checkpoints shows
  whether more helps.

### A5. Results

```
DELTA=sundial-aws SUNDIAL_WORK_REMOTE=/home/ubuntu/work bash cluster/delta/sync.sh down rlsft_v3
python scripts/train/compare_models.py --name rlsft_v3/val --models base sft rl_50 rl_100 rl_150 rl_200 rl_250 rl_300
python scripts/train/sft_val.py --name rlsft_v3/val --before sft --after rl_300
```

- The second command shows whether RL beats SFT (paired, same seeds), with PickScore.
- To evaluate checkpoints again or separately, run `NAME=rlsft_v3 INIT_LORA=... bash run.sh eval`. It skips models that
  are already done.

## B. Modal (fallback)

About $7 of credit is left on the Modal account, enough for **one short run** (80 steps, about $5) plus its
evaluation.

```
export SUNDIAL_HF_SECRET=huggingface-secret
M=~/miniconda3/envs/sundial-train/bin/modal

# train: 40 epochs = 80 steps, checkpoints at 40 and 80 (--data full = all training prompts, check = the 200 of 27 Nov)
$M run --detach sundial/train/modal_train.py --step rlsft --name rlsft_v3m --init-lora sft_v2_step600 --data full

# evaluate each checkpoint on the same validation prompts and seeds (results land in runs/sft_v1_val/rl_<step>)
$M run sundial/train/modal_sft.py --step val_rl --name sft_v1_val --data sft_v2_step600 --rl-run rlsft_v3m --rl-step 80
```

Note: the Modal evaluation does not compute PickScore.

## If something goes wrong

- **Out of memory on the L40S:** the 27 Nov runs used 80 GB A100s, and their peak was never measured. If 48 GB is not
  enough, try these in order:
  1. Lower `config.sample.train_batch_size` and `config.train.batch_size`, and raise `num_batches_per_epoch` to keep
     32 images per step. This changes the batching, not the method.
  2. Run on Modal.
- **SSIS server dies:** look in `runs/<name>/ssis_server.log`.
- **The run stops early:** checkpoints and logs written so far are kept, and `run.sh eval` evaluates whatever
  checkpoints exist.

## Open choice: soft-light anchors vs the gate

The SFT v2 data contains 87 "soft light" images for prompts with no direction, some with almost no cast shadow. Our
reward gives -1 when SSIS finds no shadow, on any prompt. So RL may push those prompts back toward hard shadows. The
main run uses the reward as it is. Watch the no-direction results in the evaluation; if they get worse, soften the
gate for prompts without a direction.
