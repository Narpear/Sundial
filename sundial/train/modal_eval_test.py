"""Test-set evaluation of an RL checkpoint on Modal, exactly as Adithya's AWS / Delta evaluation
(cluster/delta/eval.sh SPLIT=test -> scripts/train/eval_val.py --split test).

Same protocol for every model (sundial/train/val_eval.py): the 960 test prompts (data/prompts/test.jsonl, 768 with a
direction + 192 without) x seeds 1000 and 1001, Flow-GRPO's evaluation sampler (40 steps, guidance 4.5, 512 px, noise
level 0, empty negative prompt, text length 128), SD3.5-M + SFT LoRA merged + the RL LoRA on top, scored with SSIS
(the deployed sundial-verifier service) and PickScore. Output: the eval_val.py layout, which
scripts/train/test_report.py reads.

Once per Modal account, before the first run:
  modal deploy sundial/verifier/modal_ssis.py          # the SSIS service (downloads its checkpoint the first time)

  modal run --detach sundial/train/modal_eval_test.py --step eval --name vlm_v1 --checkpoint checkpoint-300 \
      --tag vlm_rl_300 --init-lora sft_v2_step600
  modal run sundial/train/modal_eval_test.py --step fetch --name vlm_v1      # -> runs/vlm_v1/test/ (no images)
  modal run sundial/train/modal_eval_test.py --step fetch --name vlm_v1 --images   # also the 1,920 images (~1 GB)

Reads <name>/checkpoints/<checkpoint>/lora and <init-lora>/lora on the sundial-train volume. Writes
<name>/test/<tag>/ (prompts with a direction) and <name>/test/nodir/<tag>/ there. Re-running skips a finished model.
"""
import io
import os
import subprocess
import tarfile
import threading
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
REMOTE = "/root/sundial_repo"
OUT, CACHE = "/out", "/cache"

app = modal.App("sundial-eval-test")
out_vol = modal.Volume.from_name("sundial-train", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

_ignore = ["**/__pycache__/**", "**/.git/**", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    # the training environment (sundial/train/modal_train.py), which eval_val.py runs in on AWS / Delta
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.40.0", "accelerate==1.4.0", "diffusers==0.33.1", "peft==0.10.0",
                 "numpy==1.26.4", "pillow==10.4.0", "tqdm==4.67.1", "huggingface-hub==0.29.1",
                 "tokenizers==0.19.1", "sentencepiece", "protobuf", "absl-py", "ml_collections", "scipy==1.15.2",
                 "modal==1.6.4")
    .env({"HF_HOME": f"{CACHE}/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "third_party/flow_grpo", f"{REMOTE}/third_party/flow_grpo", ignore=_ignore)
    .add_local_dir(ROOT / "sundial", f"{REMOTE}/sundial", ignore=_ignore)
    .add_local_dir(ROOT / "scripts", f"{REMOTE}/scripts", ignore=_ignore)
    .add_local_dir(ROOT / "data/prompts", f"{REMOTE}/data/prompts")
    .add_local_dir(ROOT / "data/reward", f"{REMOTE}/data/reward")
)


@app.function(image=image, gpu="A100-40GB", volumes={OUT: out_vol, CACHE: cache},
              secrets=[modal.Secret.from_name(os.environ.get("SUNDIAL_HF_SECRET", "huggingface"))],
              timeout=5 * 3600)
def evaluate(name: str, checkpoint: str, tag: str, init_lora: str, split: str = "test"):
    out_vol.reload()
    sft = Path(OUT) / init_lora / "lora"
    lora = Path(OUT) / name / "checkpoints" / checkpoint / "lora"
    for p in (sft, lora):
        if not (p / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"{p}/adapter_model.safetensors")
    cmd = ["python", "scripts/train/eval_val.py", "--out", f"{OUT}/{name}/{split}", "--split", split,
           "--skip-existing", "--model", f"{tag}={sft}+{lora}"]
    print("+", " ".join(cmd), flush=True)
    stop = threading.Event()

    def _commit_loop():
        while not stop.wait(300):
            try:
                out_vol.commit()
            except Exception as e:
                print("[eval] volume commit failed:", e, flush=True)

    threading.Thread(target=_commit_loop, daemon=True).start()
    try:
        subprocess.run(cmd, cwd=REMOTE, check=True,
                       env={**os.environ, "PYTHONPATH": REMOTE, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    finally:
        stop.set()
        out_vol.commit()


@app.function(image=modal.Image.debian_slim(), volumes={OUT: out_vol}, timeout=1800)
def pack(name: str, split: str = "test", images: bool = False) -> bytes:
    out_vol.reload()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(f"{OUT}/{name}/{split}", arcname=".",
              filter=lambda ti: ti if images or "/images" not in ti.name else None)
    return buf.getvalue()


@app.local_entrypoint()
def main(step: str = "eval", name: str = "vlm_v1", checkpoint: str = "checkpoint-300", tag: str = "vlm_rl_300",
         init_lora: str = "sft_v2_step600", split: str = "test", images: bool = False):
    if step == "eval":
        evaluate.remote(name, checkpoint, tag, init_lora, split)
    elif step == "fetch":
        local = ROOT / "runs" / name / split
        local.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(pack.remote(name, split, images)), mode="r:gz") as t:
            t.extractall(local, filter="data")
        print(f"-> {local}")
    else:
        raise SystemExit("--step must be eval or fetch")
