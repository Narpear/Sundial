# SUNDIAL training on AWS (one GPU machine)

This is the same setup as NCSA Delta (`cluster/delta/`), with no queue. Training and SSIS share one GPU. RL commands
are in `cluster/RL_RUNBOOK.md`.

**Machine:** `g6e.2xlarge`: one L40S GPU (48 GB), 8 CPUs, 64 GB of memory, about $2.25 an hour while running.
- **It's the only single-GPU AWS machine with enough GPU memory for training.** The 24 GB GPUs (g5, g6) are too small,
  and A100s only come in 8-GPU machines.
- **Quota:** "Running On-Demand G and VT instances" must be at least 8 in your region (Service Quotas). New accounts
  start at 0, and approval can take hours to days. With a quota of 8, only one of these machines can run at a time.

## Costs and safety

- **Billing:** a running machine is billed per second, busy or idle. A stopped machine costs only its disk (about
  $16 a month for 200 GB). Terminating it deletes everything.
- **`cluster/aws/run.sh` stops the machine** 2 minutes after every step, success or failure, unless `KEEP_ON=1`.
  `MAX_HOURS` (default 10) is a hard cap.
- **Set two AWS Budgets:**
  - **$1, credits included:** alerts if anything is charged beyond the credits.
  - **The size of your credits, with the "Credit" charge type excluded:** alerts as credits are used up.
- **Stay in one region,** and check after each session that the instance shows **Stopped**.
- **Enable MFA** on the account.

## Once: launch the machine

**EC2 → Launch instance:**
- **AMI:** from **Quick Start → Ubuntu**, choose **"Deep Learning Base AMI with Single CUDA (Ubuntu 24.04)"**, published
  by Amazon, x86_64. It includes the NVIDIA driver.
  - **Avoid look-alike community AMIs from other publishers.**
  - **Avoid very new OS versions:** SSIS is compiled with CUDA 11.7, which needs gcc 11 or older (see Setup).
- **Instance type:** `g6e.2xlarge`.
- **Key pair:** create one (RSA, `.pem`) and keep it private: `chmod 400 ~/.ssh/<key>.pem`.
- **Network:** allow SSH from your IP only.
  - **If the console fills in "My IP" as an IPv6 address,** SSH from an IPv4 connection will hang. Delete that rule
    and add one with **Custom** `<your IPv4>/32`. `curl https://checkip.amazonaws.com` shows your IPv4.
- **Storage:** 200 GiB gp3. Leave "File systems" as None.
- **Shutdown behavior:** Stop (the default).

**On your own computer,** add the machine to `~/.ssh/config`:
```
Host sundial-aws
  HostName <public IPv4 address>
  User ubuntu
  IdentityFile ~/.ssh/<key>.pem
```
The public IP changes every time the machine starts, so update `HostName` then. Check the connection with
`ssh sundial-aws nvidia-smi`, which should list an L40S.

## Once: set up (about 30-40 minutes)

1. **Install gcc 11 on the machine,** which the SSIS build needs (Ubuntu 24.04's default is gcc 13):
   ```
   ssh sundial-aws 'sudo apt-get update && sudo apt-get install -y gcc-11 g++-11 rsync'
   ```
2. **Copy the code, from your computer:** `DELTA=sundial-aws bash cluster/delta/sync.sh up`
   - This needs `third_party/flow_grpo` checked out at the commit in `third_party/flow_grpo.commit`
     (`bash setup/setup_train.sh` does this).
3. **Install environments and sources** (about 6 minutes; the machine stays on afterwards):
   ```
   ssh sundial-aws 'bash ~/sundial/cluster/aws/run.sh setup'
   ```
4. **Log in to Hugging Face on the machine,** with your own token and the SD3.5-Medium licence accepted:
   ```
   ssh sundial-aws
   export HF_HOME=~/work/hf && ~/work/envs/train/bin/huggingface-cli login
   ```
5. **Download models, compile SSIS and test everything** (about 10-25 minutes). It should end with `SETUP OK`:
   ```
   ssh sundial-aws 'KEEP_ON=1 bash ~/sundial/cluster/aws/run.sh build'
   ```
   - **If the SSIS checkpoint download from Google Drive fails,** copy `model_ssisv2_final.pth` into
     `~/work/ssis_ckpt/`. Its expected SHA-256 is in `cluster/delta/setup_build.sbatch`.

## Runs

- **Start the machine:** EC2 → Instances → Start, then update the IP in `~/.ssh/config`.
- **Run:** `ssh sundial-aws '<VARIABLES> bash ~/sundial/cluster/aws/run.sh rl'` (train, then evaluate), or `train` /
  `eval` on their own. The variables and examples are in `cluster/RL_RUNBOOK.md`.
- **Logs:** `~/sundial-<step>-<time>.log` on the machine. You can close SSH while a step runs.
- **Copy a run back** (the machine must be running):
  ```
  DELTA=sundial-aws SUNDIAL_WORK_REMOTE=/home/ubuntu/work bash cluster/delta/sync.sh down <run name>
  ```

**"Insufficient capacity" when starting:** AWS has no free L40S in that zone at the moment. Retry later. Or create an
image of the instance (Actions → Image and templates → Create image) and launch it in another zone. A running on-demand
machine is never stopped for capacity reasons; only starting can fail.
