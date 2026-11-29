"""Flow-GRPO with the VLM-judge reward (RQ2 baseline), with save / resume of the FULL training state.

Same as sundial/train/run_flow_grpo.py (Adithya's wrapper: SFT LoRA merged at load, gradient checkpointing, VAE
slicing, fixed-seed evaluations, metrics mirrored to SUNDIAL_METRICS, stop after the evaluation at num_epochs),
with two differences:

1. The reward is sundial/train/vlm_reward_fn.py (SUNDIAL_REWARD=vlm, the default here) instead of the SSIS reward
   (SUNDIAL_REWARD=sundial gives exactly the SSIS run).

2. Save / resume. Flow-GRPO itself only saves the LoRA weights, so a stopped run cannot continue. Its trainer
   (third_party/flow_grpo/scripts/train_sd3.py) is loaded from its own file with three small insertions, applied
   in memory (the file on disk is not changed):
     - every save_freq epochs, next to Flow-GRPO's LoRA checkpoint, save <SUNDIAL_OUT>/state/epoch_<E>/state.pt:
         the trainable (LoRA) weights, the AdamW state (both running averages and step counts), the fp16
         loss scale (GradScaler; Flow-GRPO trains in fp16 mixed precision), epoch and global_step, and the
         random states (python, numpy, torch CPU, torch CUDA);
     - with SUNDIAL_RESUME=1, load the newest state right after accelerator.prepare(), continue the counters from
       there, point the prompt sampler at that epoch, and restore the random states just before the loop.
   Nothing else needs saving for this config: no LR scheduler (constant lr), no EMA (rlsft config), and the
   per-prompt reward statistics are cleared every epoch. The resumed run draws its prompts
   from the same seeded sampler at the same epochs; the exact batch order right after the resume can differ
   slightly (the data loader prefetches two batches ahead), so a resumed run is statistically the same run, not a
   bit-identical replay.

    python sundial/train/run_flow_grpo_vlm.py --config sundial/train/config.py:sundial_sd3_rlsft
Run from third_party/flow_grpo; sundial/train/modal_train_vlm.py does this.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FLOW_GRPO = REPO / "third_party" / "flow_grpo"
sys.path[:0] = [str(REPO), str(FLOW_GRPO)]

# (anchor in train_sd3.py, text inserted right after it); each anchor must occur exactly once
PATCHES = [
    ("    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare("
     "transformer, optimizer, train_dataloader, test_dataloader)\n",
     "    _sundial_resume = _sundial_hooks['load'](transformer, optimizer, train_sampler, config)\n"),
    ("    epoch = 0\n    global_step = 0\n    train_iter = iter(train_dataloader)\n",
     "    epoch = _sundial_resume.get('epoch', 0)\n"
     "    global_step = _sundial_resume.get('global_step', 0)\n"
     "    _sundial_hooks['restore_rng'](_sundial_resume)\n"),
    ("        if epoch % config.save_freq == 0 and epoch > 0 and accelerator.is_main_process:\n"
     "            save_ckpt(config.save_dir, transformer, global_step, accelerator, ema, "
     "transformer_trainable_parameters, config)\n",
     "            _sundial_hooks['save'](transformer, optimizer, epoch, global_step, config)\n"),
]


def patched_source(src: str) -> str:
    for anchor, insert in PATCHES:
        n = src.count(anchor)
        if n != 1:
            raise RuntimeError(f"train_sd3.py changed: anchor found {n} times (need 1):\n{anchor}")
        src = src.replace(anchor, anchor + insert)
    return src


# ------------------------------------------------------------------ the training state

def _rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def _set_rng(s):
    import numpy as np
    import torch
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def latest_state(out: Path) -> Path | None:
    states = sorted((out / "state").glob("epoch_*/state.pt"))
    return states[-1] if states else None


def make_hooks(out: Path, on_resume):
    import torch

    def save(transformer, optimizer, epoch, global_step, config):
        d = out / "state" / f"epoch_{epoch:05d}"
        d.mkdir(parents=True, exist_ok=True)
        blob = {"trainable": {n: p.detach().cpu() for n, p in transformer.named_parameters() if p.requires_grad},
                "optimizer": optimizer.state_dict(), "epoch": epoch, "global_step": global_step,
                "rng": _rng_state(), "time": time.time()}
        scaler = getattr(optimizer, "scaler", None)   # fp16 mixed precision: the loss scale
        if scaler is not None:
            blob["scaler"] = scaler.state_dict()
        tmp = d / "state.pt.tmp"
        torch.save(blob, tmp)
        tmp.rename(d / "state.pt")   # a half-written file never looks like a state
        (out / "state" / "latest.json").write_text(json.dumps({"epoch": epoch, "global_step": global_step,
                                                               "path": str(d / "state.pt")}))
        print(f"[sundial] saved full training state at epoch {epoch} (step {global_step}) -> {d}", flush=True)

    def load(transformer, optimizer, sampler, config):
        if os.environ.get("SUNDIAL_RESUME") != "1":
            return {}
        path = latest_state(out)
        if path is None:
            raise FileNotFoundError(f"SUNDIAL_RESUME=1 but no state in {out / 'state'}")
        blob = torch.load(path, map_location="cpu", weights_only=False)
        params = dict(transformer.named_parameters())
        missing = [n for n in blob["trainable"] if n not in params]
        if missing:
            raise RuntimeError(f"state has {len(missing)} parameters this model lacks, e.g. {missing[:3]}")
        with torch.no_grad():
            for n, t in blob["trainable"].items():
                params[n].data.copy_(t.to(params[n].device, params[n].dtype))
        optimizer.load_state_dict(blob["optimizer"])
        scaler = getattr(optimizer, "scaler", None)
        if scaler is not None and blob.get("scaler"):
            scaler.load_state_dict(blob["scaler"])
        epoch = blob["epoch"]
        sampler.set_epoch(epoch * config.sample.num_batches_per_epoch)
        on_resume(epoch, config)
        print(f"[sundial] RESUMED from {path}: epoch {epoch}, step {blob['global_step']}, "
              f"{len(blob['trainable'])} LoRA tensors, optimizer state loaded", flush=True)
        return {"epoch": epoch, "global_step": blob["global_step"], "rng": blob["rng"]}

    def restore_rng(resume):
        if resume.get("rng"):
            _set_rng(resume["rng"])

    return {"save": save, "load": load, "restore_rng": restore_rng}


# ------------------------------------------------------------------ the wrapper (as run_flow_grpo.py)

def main():
    import wandb
    from absl import app

    import flow_grpo.rewards

    kind = os.environ.get("SUNDIAL_REWARD", "vlm")
    made = []

    def multi_score(device, score_dict):
        if set(score_dict) != {"sundial"}:
            raise ValueError(f"this wrapper only provides the 'sundial' reward slot, got {score_dict}")
        weights = json.loads(os.environ.get("SUNDIAL_WEIGHTS", "{}"))
        if kind == "vlm":
            from sundial.train.vlm_reward_fn import make_vlm_reward_fn
            fn = make_vlm_reward_fn(device, weights)
        elif kind == "sundial":
            from sundial.train.reward_fn import make_reward_fn
            fn = make_reward_fn(device, weights)
        else:
            raise ValueError(f"SUNDIAL_REWARD must be vlm or sundial, got {kind!r}")
        made.append(fn)
        return fn

    flow_grpo.rewards.multi_score = multi_score
    print(f"[sundial] reward: {kind}", flush=True)

    metrics = Path(os.environ.get("SUNDIAL_METRICS", "/tmp/sundial_metrics.jsonl"))

    def _is_scalar(v):
        if isinstance(v, (bool, int, float)):
            return True
        if hasattr(v, "numel"):
            return v.numel() == 1
        return hasattr(v, "item") and getattr(v, "size", None) == 1

    def mirrored(log_fn):
        def log(data, step=None, **kw):
            scalars = {k: float(v) for k, v in data.items() if _is_scalar(v)}
            if scalars:
                with metrics.open("a") as f:
                    f.write(json.dumps({"step": step, "time": round(time.time(), 1), **scalars}) + "\n")
            return log_fn(data, step=step, **kw)
        return log

    _init = wandb.init

    def init(*args, **kwargs):
        run = _init(*args, **kwargs)
        wandb.log = mirrored(wandb.log)
        return run

    wandb.init = init

    # load Flow-GRPO's trainer from its own file, with the save / resume insertions
    out = Path(os.environ.get("SUNDIAL_OUT", "logs/sundial"))
    n_evals = [0]

    def on_resume(epoch, config):
        n_evals[0] = -(-epoch // config.eval_freq)          # evaluations already done: epochs 0, f, 2f, ... < epoch
        for fn in made:
            if hasattr(fn, "set_batch"):
                fn.set_batch(epoch * config.sample.num_batches_per_epoch - 1)

    path = FLOW_GRPO / "scripts" / "train_sd3.py"
    train = types.ModuleType("train_sd3")
    train.__file__ = str(path)
    train._sundial_hooks = make_hooks(out, on_resume)
    sys.modules["train_sd3"] = train
    exec(compile(patched_source(path.read_text()), str(path), "exec"), train.__dict__)

    init_lora = os.environ.get("SUNDIAL_INIT_LORA")
    _pipeline_cls = train.StableDiffusion3Pipeline

    class _Pipeline:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            pipe = _pipeline_cls.from_pretrained(*args, **kwargs)
            pipe.vae.enable_slicing()
            if init_lora:
                from peft import PeftModel
                pipe.transformer = PeftModel.from_pretrained(pipe.transformer, init_lora).merge_and_unload()
                print(f"[sundial] merged SFT LoRA {init_lora} into the transformer (start + KL reference)", flush=True)
            if os.environ.get("SUNDIAL_GRAD_CKPT", "1") == "1":
                pipe.transformer.enable_gradient_checkpointing()
                print("[sundial] gradient checkpointing on", flush=True)
            return pipe

    train.StableDiffusion3Pipeline = _Pipeline

    _eval = train.eval

    def eval_(*args, **kwargs):
        step = args[6] if len(args) > 6 else kwargs["global_step"]
        for fn in made:
            fn.set_eval_name(f"step_{step:05d}")
        import torch
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        torch.manual_seed(int(os.environ.get("SUNDIAL_EVAL_SEED", "1000")))
        try:
            res = _eval(*args, **kwargs)
        finally:
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state_all(cuda)
        config, accelerator = args[4], args[5]
        epoch = n_evals[0] * config.eval_freq
        n_evals[0] += 1
        if epoch >= config.num_epochs:
            pipeline, ema, params = args[0], args[11], args[12]
            if accelerator.is_main_process:
                train.save_ckpt(config.save_dir, pipeline.transformer, step, accelerator, ema, params, config)
                print(f"[sundial] reached epoch {epoch} >= num_epochs {config.num_epochs}: saved checkpoint, stopping")
            accelerator.wait_for_everyone()
            sys.exit(0)
        return res

    train.eval = eval_
    app.run(train.main)


if __name__ == "__main__":
    main()
