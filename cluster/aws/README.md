# SUNDIAL training on AWS (one GPU machine)

The same setup as Delta (`cluster/delta/`), with no queue. Training and SSIS share one GPU.

**Machine:** `g6e.2xlarge`, with one L40S GPU (48 GB, the same memory as Delta's A40), 8 CPUs and 64 GB of memory. It costs about $2.25 an hour while running.

**Cost control:**
- Every step stops the machine when it finishes, and `MAX_HOURS` (default 10) is a hard cap.
- A stopped machine costs only its disk: about $16 a month for 200 GB.
- Terminate the machine when the project is over.

## Once: launch the machine (AWS console, region us-east-1)

1. **Check that the GPU quota was approved.** Service Quotas → "Running On-Demand G and VT instances" must be at least 8.
2. **EC2 → Launch instance:**
   - **Name:** `sundial`
   - **AMI:** search for "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)". It's free, from Amazon, and has the NVIDIA driver installed.
   - **Instance type:** `g6e.2xlarge`
   - **Key pair:** create one (e.g. `sundial-aws`) and keep the `.pem` file safe. Then on the laptop: `chmod 400 ~/.ssh/sundial-aws.pem`.
   - **Network:** allow SSH **from My IP** only.
   - **Storage:** 200 GiB gp3.
3. **Note the public IP address.** Add this to `~/.ssh/config` on the laptop:
   ```
   Host sundial-aws
     HostName <public IP>
     User ubuntu
     IdentityFile ~/.ssh/sundial-aws.pem
   ```
   The IP changes every time the machine is stopped and started. Update `HostName` when it does.

## Once: set up (about 1.5 hours, mostly waiting)

1. **From the laptop:** `DELTA=sundial-aws bash cluster/delta/sync.sh up`
2. **On the machine (`ssh sundial-aws`):**
   ```
   bash ~/sundial/cluster/aws/run.sh setup      # ~40 min; follow with: tail -f ~/sundial-setup-*.log
   ```
3. **When it says "Done", log in to Hugging Face.** Paste your own token; it stays on the machine.
   ```
   export HF_HOME=~/work/hf && ~/work/envs/train/bin/huggingface-cli login
   ```
4. **Build and test:**
   ```
   bash ~/sundial/cluster/aws/run.sh build      # models, compile SSIS, tests; ends with SETUP OK, then the machine stops
   ```
   If the SSIS checkpoint download from Google Drive fails, copy `model_ssisv2_final.pth` into `~/work/ssis_ckpt/`. For example, `scp` it from Delta via the laptop.

## Runs

**Start the machine:** EC2 → Instances → `sundial` → Start. Update the IP in `~/.ssh/config`, then `ssh sundial-aws`.

```
NAME=pairs_v1 KIND=pairs bash ~/sundial/cluster/aws/run.sh train
```

The variables are the same as on Delta (see `cluster/delta/README.md`). You can close SSH while it runs, and the machine stops itself when the run ends.

**Watch:** `tail -f ~/sundial-train-*.log` and `nvidia-smi`.

**Copy a run back** (the machine must be running):
```
DELTA=sundial-aws SUNDIAL_WORK_REMOTE=/home/ubuntu/work bash cluster/delta/sync.sh down pairs_v1
```
