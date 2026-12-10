"""Flow-GRPO training with the SUNDIAL reward on Modal (one A100 80 GB).

Before the first run (once per Modal account):
  modal secret create huggingface HF_TOKEN=hf_...      # a token whose account accepted the SD3.5-M licence
  modal deploy sundial/verifier/modal_ssis.py           # the SSIS service training calls (costs nothing idle)

  modal run sundial/train/modal_train.py --step smoke --name smoke      # diagnostic: 3 epochs x 32 groups, val at 0 and 2
  modal run sundial/train/modal_train.py --step check --name check_v1     # learning check: small, same mix as the full sets
  modal run sundial/train/modal_train.py --step pairs --name pairs_v1     # can training make the model obey left/right?
  modal run sundial/train/modal_train.py --step train --name sundial_v1 --epochs 64 --eval-freq 8   # stops itself after the last eval
  modal run sundial/train/modal_train.py --step fetch --name sundial_v1  # everything -> runs/sundial_v1/

`fetch` puts the whole run in runs/<name>/ (training logs; eval/step_<global step>/ with the images and their
scores from scripts/evaluation/evaluate_run.py, the same scoring as the baselines); plots with
  python scripts/train/plot_run.py --name sundial_v1 step 0 is the untuned model through the same pipeline (40 steps, guidance
4.5, seed 1000 noise). Training metrics: runs/<name>/metrics.jsonl and train_rewards.jsonl.

Stopping and continuing (--step rlsft only): every --save-freq epochs the full training state is saved next to the
LoRA checkpoint. With --max-minutes the run stops right after a save when there is no time to reach the next one.
  modal run --detach sundial/train/modal_train.py --step resume --name <run> [--max-minutes N]
On another Modal account: first python scripts/train/move_run.py --name <run> --src <profile> --dst <profile>

Defaults = Flow-GRPO's single-GPU SD3.5-M settings (sundial/train/config.py); the reward is
sundial/reward/combine.py with RewardConfig's defaults (--weights '{"alpha": 0.8}' to change any field);
prompts data/prompts/flow_grpo (train / val). Needs data/reward/pickscore_norm.json (pickscore_norm.py).
"""
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
REMOTE = "/root/sundial_repo"
OUT, CACHE = "/out", "/cache"

app = modal.App("sundial-train")
out_vol = modal.Volume.from_name("sundial-train", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

_ignore = ["**/__pycache__/**", "**/.git/**", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    # Flow-GRPO's pins (third_party/flow_grpo/setup.py), only what the SD3 trainer imports
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.40.0", "accelerate==1.4.0", "diffusers==0.33.1", "peft==0.10.0",
                 "numpy==1.26.4", "pillow==10.4.0", "tqdm==4.67.1", "wandb==0.18.7", "huggingface-hub==0.29.1",
                 "tokenizers==0.19.1", "sentencepiece", "protobuf", "absl-py", "ml_collections", "scipy==1.15.2",
                 "modal==1.6.4")
    .env({"HF_HOME": f"{CACHE}/hf", "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "third_party/flow_grpo", f"{REMOTE}/third_party/flow_grpo", ignore=_ignore)
    .add_local_dir(ROOT / "sundial", f"{REMOTE}/sundial", ignore=_ignore)
    .add_local_dir(ROOT / "data/prompts/flow_grpo", f"{REMOTE}/data/prompts/flow_grpo")
    .add_local_dir(ROOT / "data/reward", f"{REMOTE}/data/reward")   # pickscore_norm.json
)


def _smoke_dataset(dst: Path) -> Path:
    from sundial.train.datasets import build
    return build("smoke", dst, Path(f"{REMOTE}/data/prompts/flow_grpo"))


def _check_dataset(dst: Path) -> Path:
    """sundial/train/datasets.py "check": 200 training prompts in the full mix, 50 val prompts."""
    from sundial.train.datasets import build
    return build("check", dst, Path(f"{REMOTE}/data/prompts/flow_grpo"))


@app.function(image=image, gpu="A100-80GB", volumes={OUT: out_vol, CACHE: cache},
              secrets=[modal.Secret.from_name(os.environ.get("SUNDIAL_HF_SECRET", "huggingface"))], timeout=12 * 3600)
def train(name: str, config: str, epochs: int, eval_freq: int, save_freq: int, weights: str = "{}",
          max_minutes: int = 0, data: str = "full", init_lora: str = "", resume: bool = False):
    """resume: continue <name> from its newest saved state, with the settings in its settings.json (the other
    arguments are ignored, except max_minutes). If Modal restarts this call on another machine, it continues too."""
    import signal
    import sys
    import threading
    import time
    sys.path.insert(0, REMOTE)   # the repo's sundial package (prompt sets)
    from sundial.train import resume as rs
    out_vol.reload()
    run = Path(OUT) / name
    if resume:
        if rs.newest_epoch(run) is None:
            raise FileNotFoundError(f"no saved state in {run}/state (scripts/train/move_run.py copies a run here)")
        old = json.loads((run / "settings.json").read_text())
        config, epochs, eval_freq, save_freq = (old[k] for k in ("config", "epochs", "eval_freq", "save_freq"))
        weights, data, init_lora = json.dumps(old["weights"]), old["data"], old["init_lora"]
    resumable = config == "sundial_sd3_rlsft"   # the others keep an EMA copy, which is not in the saved state
    run.mkdir(parents=True, exist_ok=True)
    # launches.jsonl: one line per start. The same call id again = Modal restarted this call (preemption).
    launches, call = run / "launches.jsonl", modal.current_function_call_id()
    mine = [r for r in map(json.loads, launches.read_text().splitlines() if launches.exists() else [])
            if r["call"] == call]
    if not resume and not mine and (run / "metrics.jsonl").exists():
        raise FileExistsError(f"{run} already has a run in it: use --step resume, or another --name")
    if resumable and (resume or mine) and rs.finished(run, epochs):
        print(f"[sundial] {name} is already finished ({epochs} epochs)", flush=True)
        return
    start_epoch = (rs.newest_epoch(run) or 0) if resumable and (resume or mine) else 0
    if resume or mine:
        rs.trim_logs(run, start_epoch)
        print(f"[sundial] continuing {name} from epoch {start_epoch} of {epochs}", flush=True)
    started = mine[0]["time"] if mine else time.time()   # max_minutes covers restarts of the same call too
    with launches.open("a") as f:
        f.write(json.dumps({"call": call, "time": time.time(), "start_epoch": start_epoch,
                            "max_minutes": max_minutes}) + "\n")
    env = {**os.environ,
           "SUNDIAL_OUT": str(run), "SUNDIAL_EVAL_DIR": str(run / "eval"),
           "SUNDIAL_METRICS": str(run / "metrics.jsonl"), "SUNDIAL_TRAIN_LOG": str(run / "train_rewards.jsonl"),
           "SUNDIAL_PICKSCORE_NORM": f"{REMOTE}/data/reward/pickscore_norm.json",
           "SUNDIAL_WEIGHTS": weights, "SUNDIAL_EPOCHS": str(epochs), "SUNDIAL_EVAL_FREQ": str(eval_freq),
           "SUNDIAL_SAVE_FREQ": str(save_freq), "PYTHONPATH": REMOTE,
           "SUNDIAL_REWARD": "sundial", "SUNDIAL_RESUME": "1" if start_epoch else "0"}
    if init_lora:   # start from an SFT LoRA on this volume, at <init_lora>/lora/ (PEFT adapter files)
        env["SUNDIAL_INIT_LORA"] = f"{OUT}/{init_lora}/lora"
        if not Path(env["SUNDIAL_INIT_LORA"], "adapter_model.safetensors").exists():
            raise FileNotFoundError(env["SUNDIAL_INIT_LORA"])
    if config == "sundial_sd3_smoke":
        env["SUNDIAL_DATASET"] = str(_smoke_dataset(Path("/tmp/smoke_dataset")))
        env["SUNDIAL_SAVE_TRAIN_IMAGES"] = "1"
        (run / "smoke_train_prompts.jsonl").write_text(Path("/tmp/smoke_dataset/train_metadata.jsonl").read_text())
    elif data in ("check", "pairs", "overfit"):
        from sundial.train.datasets import build
        d = build(data, Path(f"/tmp/{data}_dataset"), Path(f"{REMOTE}/data/prompts/flow_grpo"))
        env["SUNDIAL_DATASET"] = str(d)
        for split in ("train", "test"):
            (run / f"{split}_prompts.jsonl").write_text((d / f"{split}_metadata.jsonl").read_text())
    (run / "settings.json").write_text(json.dumps({"config": config, "epochs": epochs, "eval_freq": eval_freq,
                                                   "save_freq": save_freq, "weights": json.loads(weights),
                                                   "data": data, "max_minutes": max_minutes,
                                                   "init_lora": init_lora}, indent=1))
    out_vol.commit()
    # Flow-GRPO's single-GPU launch (scripts/single_node/grpo.sh): accelerate with one process, so the
    # transformer is wrapped like in multi-GPU training (train_sd3.py uses transformer.module)
    # run_flow_grpo_vlm.py with SUNDIAL_REWARD=sundial is run_flow_grpo.py plus save / resume of the full state
    script = "run_flow_grpo_vlm.py" if resumable else "run_flow_grpo.py"
    cmd = ["accelerate", "launch", "--config_file", "scripts/accelerate_configs/multi_gpu.yaml", "--num_processes=1",
           "--main_process_port", "29501", f"{REMOTE}/sundial/train/{script}",
           f"--config={REMOTE}/sundial/train/config.py:{config}"]
    print("+", " ".join(cmd), flush=True)
    # save the volume every few minutes, so logs can be fetched (and the run judged) while it is still going
    stop = threading.Event()

    def _commit_loop():
        while not stop.wait(300):
            try:
                out_vol.commit()
            except Exception as e:  # never let a failed commit kill training
                print("[sundial] volume commit failed:", e, flush=True)

    threading.Thread(target=_commit_loop, daemon=True).start()
    deadline = started + max_minutes * 60 if max_minutes else None   # caps wall time, and so cost
    saves, stopped = [], False
    p = subprocess.Popen(cmd, cwd=f"{REMOTE}/third_party/flow_grpo", env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if "[sundial] saved full training state" in line:
                saves.append(time.time())
                rs.prune_states(run)
                out_vol.commit()   # from here on this state survives anything, including running out of credits
                stopped = rs.should_stop(saves, deadline)
            if stopped or (deadline and time.time() > deadline):
                stopped = True
                break
    finally:
        if p.poll() is None and (stopped or sys.exc_info()[0]):
            os.killpg(p.pid, signal.SIGKILL)   # accelerate and the training process it started
        code = p.wait()
        stop.set()
        out_vol.commit()
    if stopped:
        print(f"[sundial] stopped for --max-minutes {max_minutes}; newest saved epoch: {rs.newest_epoch(run)} of "
              f"{epochs}. Continue with --step resume --name {name}", flush=True)
    elif code:
        raise RuntimeError(f"training exited with code {code} (see the log above)")


@app.function(image=modal.Image.debian_slim(), volumes={OUT: out_vol}, timeout=1800)
def pack(name: str) -> bytes:
    """Everything of a run except LoRA checkpoints and saved states, as a tar."""
    out_vol.reload()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(f"{OUT}/{name}", arcname=".", filter=lambda ti: None if any(
            x in ti.name for x in ("/checkpoints", "/state", "/accelerate", "/wandb")) else ti)
    return buf.getvalue()


def fetch(name: str):
    """Download a run into runs/<name>/ (one folder per experiment) and score every evaluation:
    runs/<name>/eval/step_<global step>/{images/, manifest.jsonl, pairs.jsonl, scores.csv, report.md, summary.json}."""
    local = ROOT / "runs" / name
    local.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(pack.remote(name)), mode="r:gz") as t:
        t.extractall(local, filter="data")
    steps = sorted(d.name for d in (local / "eval").glob("step_*")) if (local / "eval").exists() else []
    if steps:
        subprocess.run(["python", str(ROOT / "scripts/evaluation/evaluate_run.py"), "--results", str(local / "eval"),
                        "--run", *steps], check=False)
    print(f"runs/{name}/: training logs, eval/{{{', '.join(steps)}}}")
    print(f"plots: python scripts/train/plot_run.py --name {name}")


@app.function(image=modal.Image.debian_slim(), volumes={OUT: out_vol}, timeout=600)
def read_logs(name: str) -> dict:
    out_vol.reload()
    run = Path(OUT) / name
    return {f: (run / f).read_text() for f in ("metrics.jsonl", "train_rewards.jsonl", "settings.json")
            if (run / f).exists()} | {"evals": sorted(p.name for p in (run / "eval").glob("step_*"))
                                      if (run / "eval").exists() else []}


def fetch_logs(name: str):
    logs = read_logs.remote(name)
    local = ROOT / "runs" / name
    local.mkdir(parents=True, exist_ok=True)
    for f, text in logs.items():
        if f != "evals":
            (local / f).write_text(text)
    print(f"runs/{name}: {', '.join(k for k in logs if k != 'evals')}; evaluations so far: {logs['evals']}")


@app.local_entrypoint()
def main(step: str = "smoke", name: str = "smoke", epochs: int = 0, eval_freq: int = 0, save_freq: int = 0,
         weights: str = "{}", max_minutes: int = 0, init_lora: str = "", data: str = "check"):
    if step == "smoke":
        train.remote(name, "sundial_sd3_smoke", epochs or 3, eval_freq or 2, save_freq or 1000, weights,
                     max_minutes or 100)
        fetch(name)
    elif step == "check":   # ~2.3 h: 48 epochs (96 optimizer steps), 50 val prompts at epochs 0, 8, ..., 48
        train.remote(name, "sundial_sd3_1gpu", epochs or 48, eval_freq or 8, save_freq or 48, weights,
                     max_minutes or 150, "check")
        fetch(name)
    elif step == "pairs":   # matched-pair test: 8 prompts (4 scenes x left/right), 200 steps, eval every 20 steps
        train.remote(name, "sundial_sd3_overfit", epochs or 100, eval_freq or 10, save_freq or 100, weights,
                     max_minutes or 270, "pairs")
        fetch(name)
    elif step == "rlsft":   # RL from an SFT model: --init-lora <SFT run on the volume, with lora/>; --data check
        # (200 prompts, the 27 Nov run) or full (all training prompts); default 40 epochs = 80 steps, checkpoint
        # every 20 epochs
        train.remote(name, "sundial_sd3_rlsft", epochs or 40, eval_freq or epochs or 40, save_freq or 20, weights,
                     max_minutes or 120, data, init_lora)
        fetch(name)
    elif step == "resume":  # continue an rlsft run from its newest saved state, on this or another Modal account
        train.remote(name, "", 0, 0, 0, max_minutes=max_minutes, resume=True)
        fetch(name)
    elif step == "logs":    # the run's logs so far (no images), while it is still going
        fetch_logs(name)
    elif step == "train":
        train.remote(name, "sundial_sd3_1gpu", epochs or 64, eval_freq or 8, save_freq or 8, weights, max_minutes)
        fetch(name)
    elif step == "fetch":
        fetch(name)
    else:
        raise SystemExit(f"unknown --step {step!r}: smoke, check, pairs, rlsft, resume, train, logs or fetch")
