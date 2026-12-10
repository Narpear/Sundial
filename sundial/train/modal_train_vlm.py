"""Flow-GRPO + VLM-judge reward (RQ2 baseline) on Modal, one A100 80 GB, with save / resume.

The same run as Adithya's SSIS run (config sundial_sd3_rlsft, from the SFT LoRA, all training prompts, 150 epochs
= 300 steps, seed 42, evaluation seed 1000), with the reward swapped (sundial/train/vlm_reward_fn.py).
Qwen2.5-VL runs on the SAME GPU as training, in its own Python environment (/opt/vlm, newer transformers),
as a local server (sundial/reward/vlm_server.py). SSIS is not used during this run.

Once per Modal account:
  modal secret create huggingface HF_TOKEN=hf_...                     # account that accepted the SD3.5-M licence
  modal volume put sundial-train <local SFT folder> <sft name>/lora    # adapter_model.safetensors + adapter_config.json

  modal run sundial/train/modal_train_vlm.py --step smoke --name vlm_smoke --init-lora <sft name>
  modal run sundial/train/modal_train_vlm.py --step resume --name vlm_smoke --init-lora <sft name> --epochs 3 --eval-freq 3
  modal run --detach sundial/train/modal_train_vlm.py --step train --name vlm_v1 --init-lora <sft name> --max-minutes 450
  modal run --detach sundial/train/modal_train_vlm.py --step resume --name vlm_v1 --init-lora <sft name> --max-minutes ...
  modal run sundial/train/modal_train_vlm.py --step status --name vlm_v1      # saved states, checkpoints, last log lines
  modal run sundial/train/modal_train_vlm.py --step fetch --name vlm_v1       # logs + evaluations -> runs/vlm_v1/

Output on the volume sundial-train, folder <name>/: settings.json, train.log, vlm_server.log, gpu.csv,
metrics.jsonl, train_rewards.jsonl, eval/step_*/ (images + manifest), checkpoints/checkpoint-<step>/lora/
(LoRA every save_freq epochs, for evaluation), state/epoch_<E>/state.pt (full training state, the newest 2 kept).
"""
import io
import json
import os
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
REMOTE = "/root/sundial_repo"
OUT, CACHE = "/out", "/cache"
VLM_PY = "/opt/vlm/bin/python"

app = modal.App("sundial-train-vlm")
out_vol = modal.Volume.from_name("sundial-train", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

_ignore = ["**/__pycache__/**", "**/.git/**", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "curl")
    # training: exactly Adithya's environment (sundial/train/modal_train.py)
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.40.0", "accelerate==1.4.0", "diffusers==0.33.1", "peft==0.10.0",
                 "numpy==1.26.4", "pillow==10.4.0", "tqdm==4.67.1", "wandb==0.18.7", "huggingface-hub==0.29.1",
                 "tokenizers==0.19.1", "sentencepiece", "protobuf", "absl-py", "ml_collections", "scipy==1.15.2",
                 "modal==1.6.4")
    # the VLM: its own environment (Qwen2.5-VL needs a newer transformers than Flow-GRPO's pin)
    .run_commands(
        "python -m venv /opt/vlm",
        "/opt/vlm/bin/pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 "
        "--index-url https://download.pytorch.org/whl/cu124",
        "/opt/vlm/bin/pip install --no-cache-dir transformers==4.57.1 accelerate==1.10.1 pillow",
    )
    .env({"HF_HOME": f"{CACHE}/hf", "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "third_party/flow_grpo", f"{REMOTE}/third_party/flow_grpo", ignore=_ignore)
    .add_local_dir(ROOT / "sundial", f"{REMOTE}/sundial", ignore=_ignore)
    .add_local_dir(ROOT / "data/prompts/flow_grpo", f"{REMOTE}/data/prompts/flow_grpo")
    .add_local_dir(ROOT / "data/reward", f"{REMOTE}/data/reward")
)


def _prune_states(run: Path, keep: int = 2):
    states = sorted((run / "state").glob("epoch_*"))
    for d in states[:-keep]:
        for f in d.iterdir():
            f.unlink()
        d.rmdir()


@app.function(image=image, gpu="A100-80GB", volumes={OUT: out_vol, CACHE: cache},
              secrets=[modal.Secret.from_name(os.environ.get("SUNDIAL_HF_SECRET", "huggingface"))],
              timeout=20 * 3600)
def train(name: str, config: str, epochs: int, eval_freq: int, save_freq: int, weights: str = "{}",
          max_minutes: int = 0, data: str = "full", init_lora: str = "", resume: bool = False,
          vlm_model: str = "qwen2.5", reward: str = "vlm"):
    import sys
    sys.path.insert(0, REMOTE)
    out_vol.reload()
    run = Path(OUT) / name
    run.mkdir(parents=True, exist_ok=True)
    if resume and not list((run / "state").glob("epoch_*/state.pt")):
        raise FileNotFoundError(f"--step resume: no saved state in {run}/state (copy it to this account first)")
    if not resume and (run / "metrics.jsonl").exists():
        raise FileExistsError(f"{run} already has a run in it: use --step resume, or another --name")
    env = {**os.environ,
           "SUNDIAL_REWARD": reward, "SUNDIAL_OUT": str(run), "SUNDIAL_EVAL_DIR": str(run / "eval"),
           "SUNDIAL_METRICS": str(run / "metrics.jsonl"), "SUNDIAL_TRAIN_LOG": str(run / "train_rewards.jsonl"),
           "SUNDIAL_PICKSCORE_NORM": f"{REMOTE}/data/reward/pickscore_norm.json",
           "SUNDIAL_WEIGHTS": weights, "SUNDIAL_EPOCHS": str(epochs), "SUNDIAL_EVAL_FREQ": str(eval_freq),
           "SUNDIAL_SAVE_FREQ": str(save_freq), "PYTHONPATH": REMOTE, "SUNDIAL_VLM_URL": "http://127.0.0.1:8766",
           "SUNDIAL_RESUME": "1" if resume else "0"}
    if init_lora:
        env["SUNDIAL_INIT_LORA"] = f"{OUT}/{init_lora}/lora"
        if not Path(env["SUNDIAL_INIT_LORA"], "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"{env['SUNDIAL_INIT_LORA']}/adapter_model.safetensors (upload the SFT LoRA)")
    from sundial.train.datasets import build
    d = build(data, Path(f"/tmp/{data}_dataset"), Path(f"{REMOTE}/data/prompts/flow_grpo"))
    env["SUNDIAL_DATASET"] = str(d)
    for split in ("train", "test"):
        (run / f"{split}_prompts.jsonl").write_text((d / f"{split}_metadata.jsonl").read_text())
    settings = {"reward": reward, "vlm_model": vlm_model, "config": config, "epochs": epochs, "eval_freq": eval_freq,
                "save_freq": save_freq, "weights": json.loads(weights), "data": data, "init_lora": init_lora,
                "max_minutes": max_minutes}
    with (run / "settings.json").open("a") as f:   # one line per launch (first run, then each resume)
        f.write(json.dumps({**settings, "resume": resume, "started": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")

    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu", "--format=csv",
                            "-l", "60"], stdout=open(run / "gpu.csv", "a"))
    vlm = None
    if reward == "vlm":   # the VLM server on this GPU (not needed for the SSIS reward, which calls sundial-verifier)
        vlm_log = open(run / "vlm_server.log", "a")
        vlm = subprocess.Popen([VLM_PY, f"{REMOTE}/sundial/reward/vlm_server.py", "--model", vlm_model, "--port",
                                "8766"], cwd=REMOTE, env={**env, "PYTHONPATH": REMOTE}, stdout=vlm_log,
                               stderr=subprocess.STDOUT)
    for _ in range(180 if vlm else 0):
        if vlm.poll() is not None:
            raise RuntimeError("VLM server died:\n" + (run / "vlm_server.log").read_text()[-3000:])
        if subprocess.run(["curl", "-sf", "http://127.0.0.1:8766/health"], capture_output=True).returncode == 0:
            break
        time.sleep(5)
    else:
        if vlm:
            raise RuntimeError("VLM server not ready after 15 min")
    print(f"[sundial] reward: {reward}" + (" (VLM server ready)" if vlm else ""), flush=True)

    stop = threading.Event()

    def _commit_loop():
        while not stop.wait(300):
            try:
                _prune_states(run)
                out_vol.commit()
            except Exception as e:
                print("[sundial] volume commit failed:", e, flush=True)

    threading.Thread(target=_commit_loop, daemon=True).start()
    cmd = ["accelerate", "launch", "--config_file", "scripts/accelerate_configs/multi_gpu.yaml", "--num_processes=1",
           "--main_process_port", "29501", f"{REMOTE}/sundial/train/run_flow_grpo_vlm.py",
           f"--config={REMOTE}/sundial/train/config.py:{config}"]
    print("+", " ".join(cmd), flush=True)
    try:
        with open(run / "train.log", "a") as log:
            p = subprocess.Popen(cmd, cwd=f"{REMOTE}/third_party/flow_grpo", stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True,
                                 env={**env, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
            deadline = time.time() + max_minutes * 60 if max_minutes else None
            for line in p.stdout:   # to the Modal log and to train.log
                print(line, end="", flush=True)
                log.write(line)
                if deadline and time.time() > deadline:
                    print(f"[sundial] --max-minutes {max_minutes} reached: stopping (resume from the last state)",
                          flush=True)
                    p.kill()
                    break
            p.wait()
    finally:
        stop.set()
        if vlm:
            vlm.kill()
        smi.kill()
        _prune_states(run)
        out_vol.commit()


@app.function(image=modal.Image.debian_slim(), volumes={OUT: out_vol}, timeout=1800)
def pack(name: str) -> bytes:
    """Logs + evaluations of a run (no checkpoints, no states), as a tar."""
    out_vol.reload()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(f"{OUT}/{name}", arcname=".", filter=lambda ti: None if any(
            s in ti.name for s in ("/checkpoints", "/state", "/accelerate", "/wandb")) else ti)
    return buf.getvalue()


@app.function(image=modal.Image.debian_slim(), volumes={OUT: out_vol}, timeout=600)
def status_remote(name: str) -> dict:
    out_vol.reload()
    run = Path(OUT) / name
    tail = (run / "train.log").read_text()[-2500:] if (run / "train.log").exists() else ""
    return {"states": sorted(p.parent.name for p in (run / "state").glob("epoch_*/state.pt")),
            "latest": json.loads((run / "state/latest.json").read_text()) if (run / "state/latest.json").exists()
            else None,
            "checkpoints": sorted(p.name for p in (run / "checkpoints").glob("checkpoint-*")),
            "evals": sorted(p.name for p in (run / "eval").glob("step_*")), "tail": tail}


@app.local_entrypoint()
def main(step: str = "smoke", name: str = "vlm_smoke", init_lora: str = "", epochs: int = 0, eval_freq: int = 0,
         save_freq: int = 0, max_minutes: int = 0, weights: str = "{}", data: str = "", vlm_model: str = "qwen2.5",
         reward: str = "vlm"):
    # --reward sundial: the SSIS reward (needs sundial-verifier deployed on this account), e.g. for ablations:
    #   modal run --detach sundial/train/modal_train_vlm.py --step train --reward sundial --weights '{"beta": 0.0}' ...
    if step in ("smoke", "train", "resume") and not init_lora:
        raise SystemExit("--init-lora <sft name> is required (the SFT LoRA folder on the sundial-train volume)")
    if step == "smoke":     # 2 epochs on the small 'check' prompt set; full state saved at epoch 1
        train.remote(name, "sundial_sd3_rlsft", epochs or 2, eval_freq or 2, save_freq or 1, weights,
                     max_minutes or 60, data or "check", init_lora, False, vlm_model, reward)
    elif step == "train":   # the real run: Adithya's settings, state every 10 epochs
        train.remote(name, "sundial_sd3_rlsft", epochs or 150, eval_freq or epochs or 150, save_freq or 10, weights,
                     max_minutes, data or "full", init_lora, False, vlm_model, reward)
    elif step == "resume":  # same settings as the run being continued
        train.remote(name, "sundial_sd3_rlsft", epochs or 150, eval_freq or epochs or 150, save_freq or 10, weights,
                     max_minutes, data or ("check" if "smoke" in name else "full"), init_lora, True, vlm_model, reward)
    elif step == "status":
        s = status_remote.remote(name)
        print(json.dumps({k: v for k, v in s.items() if k != "tail"}, indent=1))
        print("--- last lines of train.log ---\n" + s["tail"])
    elif step == "fetch":
        local = ROOT / "runs" / name
        local.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(pack.remote(name)), mode="r:gz") as t:
            t.extractall(local, filter="data")
        print(f"-> {local}")
    else:
        raise SystemExit("--step must be smoke, train, resume, status or fetch")
