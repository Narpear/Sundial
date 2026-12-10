"""Bookkeeping for stopping and continuing an RL run (sundial/train/modal_train.py). Standard library only.

The training state itself (LoRA weights, AdamW, loss scale, counters, random states) is written and loaded by
sundial/train/run_flow_grpo_vlm.py, in <run>/state/epoch_<E>/state.pt. This file finds it, removes what was logged
after it, and decides when to stop.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

# config sundial_sd3_rlsft (Flow-GRPO's single-GPU settings): per epoch, 8 sampling batches and 2 optimizer steps
BATCHES_PER_EPOCH, STEPS_PER_EPOCH = 8, 2


def newest_epoch(run: Path) -> int | None:
    """Epoch of the newest complete state (a half-written one has no state.pt yet)."""
    epochs = [int(p.parent.name.split("_")[1]) for p in (Path(run) / "state").glob("epoch_*/state.pt")]
    return max(epochs, default=None)


def finished(run: Path, epochs: int) -> bool:
    ck = Path(run) / "checkpoints" / f"checkpoint-{epochs * STEPS_PER_EPOCH}" / "lora" / "adapter_model.safetensors"
    return ck.exists()


def prune_states(run: Path, keep: int = 2) -> None:
    """Keep the newest `keep` complete states (each holds the optimizer too, so they are large)."""
    for p in sorted((Path(run) / "state").glob("epoch_*/state.pt"))[:-keep]:
        shutil.rmtree(p.parent)


def _keep_lines(path: Path, keep) -> None:
    if not path.exists():
        return
    out = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:   # the line being written when the run was killed
            continue
        if keep(row):
            out.append(line + "\n")
    path.write_text("".join(out))


def trim_logs(run: Path, epoch: int) -> None:
    """Drop everything logged at or after `epoch`, which the continued run does again (epoch 0 = all of it)."""
    run, step = Path(run), epoch * STEPS_PER_EPOCH
    _keep_lines(run / "metrics.jsonl", lambda r: (r.get("step") or 0) < step)
    _keep_lines(run / "train_rewards.jsonl", lambda r: r["batch"] < epoch * BATCHES_PER_EPOCH)
    for d in (run / "eval").glob("step_*"):
        if int(d.name.split("_")[1]) >= step:
            shutil.rmtree(d)


def should_stop(save_times: list[float], deadline: float | None) -> bool:
    """Right after a save: is there too little time left to reach the next one? (Needs two saves to know the pace.)"""
    if deadline is None or len(save_times) < 2:
        return False
    return save_times[-1] + 1.05 * (save_times[-1] - save_times[-2]) > deadline
