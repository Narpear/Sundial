"""Run Flow-GRPO's SD3 trainer (third_party/flow_grpo/scripts/train_sd3.py) with the SUNDIAL reward.

Nothing in Flow-GRPO is edited. Before its main() runs, this script:
  - replaces flow_grpo.rewards.multi_score with sundial/train/reward_fn.py (config.reward_fn = {"sundial": 1.0});
  - wraps its eval() so each evaluation's images and SSIS output go to SUNDIAL_EVAL_DIR/step_<global step>/,
    with the same starting noise every time (seed SUNDIAL_EVAL_SEED, default 1000);
  - mirrors every scalar wandb.log() to SUNDIAL_METRICS (JSON lines), so no wandb account is needed
    (run with WANDB_MODE=offline);
  - stops the run: Flow-GRPO's loop is `while True` and ignores config.num_epochs. Its eval() runs at the
    start of every eval_freq-th epoch, so after the evaluation at epoch >= num_epochs the wrapper saves a
    final checkpoint and exits.

    python sundial/train/run_flow_grpo.py --config sundial/train/config.py:sundial_sd3_1gpu
Run from third_party/flow_grpo (Flow-GRPO uses relative paths); sundial/train/modal_train.py does this.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FLOW_GRPO = REPO / "third_party" / "flow_grpo"
sys.path[:0] = [str(REPO), str(FLOW_GRPO)]


def main():
    import wandb
    from absl import app

    import flow_grpo.rewards
    from sundial.train.reward_fn import make_reward_fn

    made = []

    def multi_score(device, score_dict):
        if set(score_dict) != {"sundial"}:
            raise ValueError(f"this wrapper only provides the 'sundial' reward, got {score_dict}")
        fn = make_reward_fn(device, json.loads(os.environ.get("SUNDIAL_WEIGHTS", "{}")))
        made.append(fn)
        return fn

    flow_grpo.rewards.multi_score = multi_score

    metrics = Path(os.environ.get("SUNDIAL_METRICS", "/tmp/sundial_metrics.jsonl"))

    def _is_scalar(v):
        """Python numbers, numpy scalars and one-element torch tensors (Flow-GRPO logs kl, loss... as tensors)."""
        if isinstance(v, (bool, int, float)):
            return True
        if hasattr(v, "numel"):       # torch.Tensor: .size is a method, so check numel()
            return v.numel() == 1
        return hasattr(v, "item") and getattr(v, "size", None) == 1   # numpy

    def mirrored(log_fn):
        def log(data, step=None, **kw):
            scalars = {k: float(v) for k, v in data.items() if _is_scalar(v)}
            if scalars:
                with metrics.open("a") as f:
                    f.write(json.dumps({"step": step, "time": round(time.time(), 1), **scalars}) + "\n")
            return log_fn(data, step=step, **kw)
        return log

    # wandb.init() replaces wandb.log with the run's own log, so wrap it again after every init
    _init = wandb.init

    def init(*args, **kwargs):
        run = _init(*args, **kwargs)
        wandb.log = mirrored(wandb.log)
        return run

    wandb.init = init

    spec = importlib.util.spec_from_file_location("train_sd3", FLOW_GRPO / "scripts" / "train_sd3.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)

    # Start from an SFT model (SUNDIAL_INIT_LORA = a LoRA folder saved by sundial/train/modal_sft.py): merge it into
    # the transformer as soon as the pipeline loads, before Flow-GRPO adds its own fresh LoRA. Flow-GRPO's KL
    # reference is "the transformer with the LoRA disabled", which is then the SFT model, not the untrained one.
    # Also: decode latents to images one at a time (VAE slicing). Same images, much lower peak memory; on a 48 GB
    # GPU the 16-image validation decode ran out of memory without it.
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
                # recompute block activations in the backward pass instead of storing them: identical gradients,
                # much less memory (the 48 GB L40S runs out without it), some extra compute in the update only
                pipe.transformer.enable_gradient_checkpointing()
                print("[sundial] gradient checkpointing on", flush=True)
            return pipe

    train.StableDiffusion3Pipeline = _Pipeline

    _eval = train.eval
    n_evals = [0]

    def eval_(*args, **kwargs):
        # eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, reward_fn,
        #      executor, autocast, num_train_timesteps, ema, transformer_trainable_parameters)
        step = args[6] if len(args) > 6 else kwargs["global_step"]
        for fn in made:
            fn.set_eval_name(f"step_{step:05d}")
        # same starting noise at every evaluation, so checkpoints are compared on identical seeds;
        # the training random state is restored afterwards
        import torch
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        torch.manual_seed(int(os.environ.get("SUNDIAL_EVAL_SEED", "1000")))
        try:
            out = _eval(*args, **kwargs)
        finally:
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state_all(cuda)
        config, accelerator = args[4], args[5]
        epoch = n_evals[0] * config.eval_freq   # eval() is called at epochs 0, eval_freq, 2 * eval_freq, ...
        n_evals[0] += 1
        if epoch >= config.num_epochs:
            pipeline, ema, params = args[0], args[11], args[12]
            if accelerator.is_main_process:
                train.save_ckpt(config.save_dir, pipeline.transformer, step, accelerator, ema, params, config)
                print(f"[sundial] reached epoch {epoch} >= num_epochs {config.num_epochs}: saved checkpoint, stopping")
            accelerator.wait_for_everyone()
            sys.exit(0)
        return out

    train.eval = eval_
    app.run(train.main)


if __name__ == "__main__":
    main()
