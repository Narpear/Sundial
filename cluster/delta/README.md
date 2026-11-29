# SUNDIAL training on NCSA Delta

Training runs on one Delta GPU. SSIS (the shadow detector) runs on the same GPU in its own Python environment, so nothing is billed on Modal.

Use **Delta, not DeltaAI**. DeltaAI's GH200s are ARM machines, and SSIS's old stack (torch 2.0.1, CUDA 11.7, detectron2) is not built for them.

**Storage:** everything goes under `$SUNDIAL_WORK` on `/work`. Your home folder holds only 100 GB.

## One-time setup

0. **Copy the repo to Delta, from your own computer.** This includes uncommitted work and `third_party/flow_grpo`.
   ```
   DELTA=<user>@login.delta.ncsa.illinois.edu bash cluster/delta/sync.sh up
   ```
1. **Build the environments and download sources, on a Delta login node.** Takes about 40 minutes.
   ```
   export SUNDIAL_WORK=/work/hdd/<allocation>/$USER
   bash ~/sundial/cluster/delta/setup_login.sh
   ```
2. **Get the SSIS checkpoint if the Google Drive download failed.** Fetch it on your computer (here from a Modal volume that has it), then copy it over:
   ```
   modal volume get sundial-verifier ssis_ckpt/model_ssisv2_final.pth ./model_ssisv2_final.pth
   scp model_ssisv2_final.pth <user>@login.delta.ncsa.illinois.edu:$SUNDIAL_WORK/ssis_ckpt/
   ```
3. **Download the models.** Accept the SD3.5-M licence on Hugging Face first. Your token stays on Delta.
   ```
   export HF_HOME=$SUNDIAL_WORK/hf && $SUNDIAL_WORK/envs/train/bin/huggingface-cli login
   bash ~/sundial/cluster/delta/download_models.sh
   ```
4. **Compile SSIS and test the full chain.** This is one GPU job, about 45 minutes. It should end with `SETUP OK`.
   ```
   sbatch -A <account> ~/sundial/cluster/delta/setup_build.sbatch
   ```

## Runs

Submit runs from `~/sundial`, with `SUNDIAL_WORK` exported.

| What | Command |
|---|---|
| Memory and speed test (~30 min) | `NAME=memtest EPOCHS=2 EVAL_FREQ=1 sbatch -A <account> --time=00:50:00 cluster/delta/train.sbatch` |
| Matched-pair test (200 steps) | `NAME=pairs_v1 KIND=pairs sbatch -A <account> cluster/delta/train.sbatch` |
| RL from an SFT LoRA | see `cluster/RL_RUNBOOK.md` (same variables, plus `INIT_LORA`) |
| RL from the base model | `NAME=main_v1 KIND=full CONFIG=sundial_sd3_1gpu EPOCHS=200 EVAL_FREQ=8 sbatch -A <account> --time=24:00:00 cluster/delta/train.sbatch` |

**Following a run:**
- Job status: `squeue -u $USER`
- Job log: `tail -f sundial-*.out`
- Progress: `$SUNDIAL_WORK/envs/train/bin/python scripts/train/progress.py` (after copying the logs back)

**Copying a run back to your computer** (all of it except checkpoints), then making the plots:
```
DELTA=<user>@login.delta.ncsa.illinois.edu bash cluster/delta/sync.sh down <name>
python scripts/train/plot_run.py --name <name>
```

**Choosing a GPU:** the default partition is `gpuA40x4` (48 GB). The memory test records peak memory in `gpu.csv`. If it fits in 40 GB, `--partition=gpuA100x4` is faster. Check the credit cost per GPU type with `accounts` before switching.
