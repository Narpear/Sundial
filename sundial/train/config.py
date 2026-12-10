"""Flow-GRPO configs for SUNDIAL. Start from Flow-GRPO's own single-GPU SD3.5-M config
(config/grpo.py:general_ocr_sd3_1gpu: 512 px, 10 sampling steps / 40 at eval, guidance 4.5, group of 8,
LoRA r 32, lr 3e-4, KL beta 0.04, noise level 0.7, global std) and change only the data and the reward.

    --config sundial/train/config.py:sundial_sd3_1gpu      the training run
    --config sundial/train/config.py:sundial_sd3_smoke     a few minutes: does everything run end to end?

Paths come from the environment (set by sundial/train/modal_train.py):
    SUNDIAL_DATASET   folder with train_metadata.jsonl / test_metadata.jsonl (default data/prompts/flow_grpo)
    SUNDIAL_OUT       where checkpoints and logs go
"""
import importlib.util
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("flow_grpo_config", REPO / "third_party/flow_grpo/config/grpo.py")
_grpo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_grpo)


def sundial_sd3_1gpu():
    config = _grpo.general_ocr_sd3_1gpu()
    config.dataset = os.environ.get("SUNDIAL_DATASET", str(REPO / "data/prompts/flow_grpo"))
    config.prompt_fn = "geneval"          # reads <split>_metadata.jsonl and passes each line as metadata
    config.reward_fn = {"sundial": 1.0}   # sundial/train/reward_fn.py (Algorithm 1)
    out = os.environ.get("SUNDIAL_OUT", "logs/sundial")
    config.save_dir = out
    config.logdir = os.path.join(out, "accelerate")
    config.run_name = "sundial"
    # 2 optimizer steps per epoch; evaluation uses EMA weights, which update every 8 steps (4 epochs), so
    # evaluate every 8 epochs (16 steps). The run stops after the evaluation at num_epochs (run_flow_grpo.py),
    # so num_epochs should be a multiple of eval_freq.
    config.eval_freq = int(os.environ.get("SUNDIAL_EVAL_FREQ", "8"))   # epochs; epoch 0 = untuned model
    config.save_freq = int(os.environ.get("SUNDIAL_SAVE_FREQ", "8"))
    config.num_epochs = int(os.environ.get("SUNDIAL_EPOCHS", "64"))
    return config


def sundial_sd3_overfit():
    """Can direction be learned at all? 8 left/right prompts (sundial/train/datasets.py "overfit"), trained
    over and over, evaluated on the same 8 prompts x 4 noises. No EMA, so each evaluation shows the current
    weights. Defaults: 100 epochs = 200 optimizer steps, evaluation every 10 epochs (20 steps)."""
    config = sundial_sd3_1gpu()
    config.train.ema = False
    config.eval_freq = int(os.environ.get("SUNDIAL_EVAL_FREQ", "10"))
    config.save_freq = int(os.environ.get("SUNDIAL_SAVE_FREQ", "50"))
    config.num_epochs = int(os.environ.get("SUNDIAL_EPOCHS", "100"))
    return config


def sundial_sd3_rlsft():
    """RL on top of an SFT model (SUNDIAL_INIT_LORA, see run_flow_grpo.py). Flow-GRPO's standard single-GPU
    settings; no EMA, so a saved checkpoint is the current weights. Evaluates at the start and the end only
    (the real comparison is on the validation prompts, cluster/delta/eval.sh / scripts/train/eval_val.py); checkpoint
    every SUNDIAL_SAVE_FREQ epochs. Defaults: 40 epochs = 80 optimizer steps, a checkpoint at 20."""
    config = sundial_sd3_1gpu()
    config.train.ema = False
    config.num_epochs = int(os.environ.get("SUNDIAL_EPOCHS", "40"))
    config.eval_freq = int(os.environ.get("SUNDIAL_EVAL_FREQ", str(config.num_epochs)))
    config.save_freq = int(os.environ.get("SUNDIAL_SAVE_FREQ", "20"))
    return config


def _check_eval_spacing(config):
    steps_per_epoch = (config.sample.num_batches_per_epoch // config.train.gradient_accumulation_steps
                       * config.train.num_inner_epochs)
    every = getattr(config.train, "ema_update_step_interval", 8)
    if config.train.ema and config.eval_freq * steps_per_epoch < every:
        raise ValueError(f"eval every {config.eval_freq} epochs = {config.eval_freq * steps_per_epoch} optimizer steps, "
                         f"fewer than the EMA update interval ({every}): some evaluations would repeat the last one")
    if config.num_epochs % config.eval_freq:
        raise ValueError(f"num_epochs {config.num_epochs} must be a multiple of eval_freq {config.eval_freq} "
                         "(the run stops at an evaluation)")


def sundial_sd3_smoke():
    """Diagnostic run: 32 groups of 8 per epoch (a group = one prompt), 2 optimizer steps per epoch,
    full val evaluation at epoch 0 and after `SUNDIAL_EVAL_FREQ` epochs."""
    config = sundial_sd3_1gpu()
    config.sample.num_batches_per_epoch = int(os.environ.get("SUNDIAL_BATCHES", "32"))  # must be even
    config.train.gradient_accumulation_steps = config.sample.num_batches_per_epoch // 2
    config.num_epochs = int(os.environ.get("SUNDIAL_EPOCHS", "3"))
    config.eval_freq = int(os.environ.get("SUNDIAL_EVAL_FREQ", "2"))
    config.save_freq = 1000
    return config


def get_config(name):
    """ml_collections loads `config.py:<name>` by calling get_config(<name>)."""
    config = globals()[name]()
    if name != "sundial_sd3_smoke":   # the smoke run is a pipeline check, not a learning run
        _check_eval_spacing(config)
    return config
