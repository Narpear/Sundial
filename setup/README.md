# Setup

[← Main page](../README.md)

Generation, SSIS and scoring need different software, so there are three places code runs:

| Environment | For | Needs | Create |
| --- | --- | --- | --- |
| `sundial-data` | prompts, labelling, reward, evaluation, tests | any laptop | `conda env create -f setup/data.yml` |
| `sundial-train` | generating images, evaluating checkpoints, RL on AWS / Delta. Also runs everything above | NVIDIA GPU (8 GB is enough to generate) | `conda env create -f setup/train.yml` |
| Modal | SSIS (its own old CUDA build), LGTM, SFT, RL training, the VLM judge | Modal account; nothing to build locally | `pip install modal && modal token new` |

## First time

```bash
conda env create -f setup/data.yml
conda activate sundial-data
pip install modal && modal token new   # only to run SSIS, LGTM or training
pip install matplotlib                 # only for the figures of compare_runs.py
python setup/check_env.py              # MISSING is fine for packages of another environment
python -m pytest -q
```

GPU machine:

```bash
conda env create -f setup/train.yml
conda activate sundial-train
huggingface-cli login                  # first accept the license on the SD3.5-Medium Hugging Face page
python setup/check_env.py              # must show your GPU and "logged in"
bash setup/setup_train.sh              # for training and checkpoint evaluation: adds Flow-GRPO
```

LGTM, SFT and RL on Modal also need a Modal secret named `huggingface` holding your `HF_TOKEN` (another name:
set `SUNDIAL_HF_SECRET`). Training and evaluation call the SSIS service: `modal deploy sundial/verifier/modal_ssis.py`
once per Modal account.

## Pinned versions

| Where | Versions | Defined in |
| --- | --- | --- |
| `sundial-data` | Python 3.11, pytest | `data.yml` (`requirements-data.txt` for pip) |
| `sundial-train` | Python 3.11, torch 2.5.1 (CUDA 12.4), diffusers 0.32.2, transformers 4.47.1, accelerate 1.2.1, peft 0.14.0 | `train.yml` |
| LGTM on Modal | same torch, diffusers, transformers, accelerate | `sundial/baselines/modal_lgtm*.py` |
| SSIS on Modal | Python 3.11, torch 2.0.1 (CUDA 11.7), SSIS `9a1cac2`, detectron2 `247691a`, checkpoint checked by SHA-256 | `sundial/verifier/modal_ssis.py` |

Score with Python 3.11 so that results match git exactly (other versions change the last digit of some numbers).

## Problems

| Problem | Fix |
| --- | --- |
| "No CUDA GPU found" | wrong environment or no NVIDIA driver: `python setup/check_env.py` |
| Generation dies with no error, or "Killed" | out of RAM. On WSL: set `memory=24GB` under `[wsl2]` in `%UserProfile%\.wslconfig`, then `wsl --shutdown` |
| A Modal command cannot find `huggingface` | create the secret above |
