"""Run Adithya's scripts/run_baseline.py unchanged on a Modal L40S (SD3.5 untuned + LGTM).

    modal run --detach sundial/baselines/modal_run_baseline.py --name test_sd35_base
    modal run --detach sundial/baselines/modal_run_baseline.py --name test_sd35_lgtm --lgtm

LGTM settings (agreed Nov 24): channel 7 (0-based), strength 1, radius 0.25, point mask on the light
side, direction text removed from the prompt. SD3.5 settings: 512x512, 40 steps, guidance 4.5, seed 1000.
Outputs on the "sundial-baselines" volume under lgtm_final/<name>/ (images/ + manifest.jsonl).
Download:  modal volume get sundial-baselines lgtm_final/<name> runs/
"""
import subprocess
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
VOL = "/vol"
CACHE = "/cache"

LGTM_ARGS = ["--lgtm", "--channel", "7", "--strength", "1", "--radius", "0.25", "--shape", "point",
             "--no-direction-text"]

app = modal.App("sundial-run-baseline")
vol = modal.Volume.from_name("sundial-baselines", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("diffusers==0.32.2", "transformers==4.47.1", "accelerate==1.2.1", "sentencepiece==0.2.0",
                 "protobuf==5.29.2", "huggingface_hub", "numpy", "pillow")
    .env({"HF_HOME": f"{CACHE}/hf"})
    .add_local_dir(ROOT / "sundial", "/root/sundial", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "scripts", "/root/scripts", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "data" / "prompts", "/root/data/prompts")
)


@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface")], timeout=4 * 3600)
def run(args: list):
    print("python scripts/run_baseline.py " + " ".join(args), flush=True)
    subprocess.run(["python", "scripts/run_baseline.py", *args], cwd="/root", check=True)
    vol.commit()


@app.local_entrypoint()
def main(name: str, lgtm: bool = False, prompts: str = "data/prompts/test.jsonl", limit: int = 0):
    args = ["--model", "sd35", "--prompts", prompts, "--out", f"{VOL}/lgtm_final/{name}", "--resume",
            "--t5-gpu-gb", "40"]
    if lgtm:
        args += LGTM_ARGS
    if limit:
        args += ["--limit", str(limit)]
    run.remote(args)
