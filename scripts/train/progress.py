"""Is a Flow-GRPO run learning? Plain-number summary of its training log, in blocks of epochs.

    python scripts/train/progress.py --name check_v1 [--images-per-epoch 64] [--block 6]

Reads runs/<name>/train_rewards.jsonl (fetch it with `modal_train.py --step logs`). For each block of epochs:
left/right prompts - average reward, share of images with the shadow on the requested side (offset > 0.1
object widths, as in evaluation), share with no shadow; no-direction prompts - share with a shadow, and on
two-object prompts the share whose shadows conflict (R_cons < 0.7); PickScore for image quality; plus KL
and loss from metrics.jsonl when logged.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

STEPS_PER_EPOCH = 2


def share(xs, f):
    return sum(1 for x in xs if f(x)) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="check_v1")
    ap.add_argument("--images-per-epoch", type=int, default=64)
    ap.add_argument("--block", type=int, default=6, help="epochs per row")
    a = ap.parse_args()
    run = Path("runs") / a.name
    rows = [json.loads(l) for l in (run / "train_rewards.jsonl").open()]
    metrics = [json.loads(l) for l in (run / "metrics.jsonl").open()] if (run / "metrics.jsonl").exists() else []
    per = a.images_per_epoch * a.block
    print(f"{a.name}: {len(rows)} training images = {len(rows) / a.images_per_epoch:.1f} epochs "
          f"= {len(rows) / a.images_per_epoch * STEPS_PER_EPOCH:.0f} optimizer steps\n")
    print("steps    | LEFT/RIGHT: reward  correct side  no shadow | NO DIRECTION: has shadow  2-obj conflicts | PickScore | KL      loss")
    for i in range(0, len(rows), per):
        b = rows[i:i + per]
        e0, e1 = i // a.images_per_epoch, (i + len(b)) // a.images_per_epoch
        s0, s1 = e0 * STEPS_PER_EPOCH, e1 * STEPS_PER_EPOCH
        lr = [x for x in b if x["direction"]]
        nd = [x for x in b if not x["direction"]]
        nd2 = [x for x in nd if (x.get("n_objects") or 1) >= 2]
        ms = [m for m in metrics if m.get("step") is not None and s0 <= m["step"] < s1]
        kl = [m["kl_loss"] for m in ms if "kl_loss" in m]
        loss = [m["loss"] for m in ms if "loss" in m]
        print(f"{s0:3d}-{s1:3d}  |   {st.mean(x['reward'] for x in lr):+.2f}      "
              f"{share(lr, lambda x: x['r_dir'] is not None and x['r_dir'] * 0.15 > 0.1):5.0%}       "
              f"{share(lr, lambda x: not x['shadow_found']):5.0%}    |     "
              f"{share(nd, lambda x: x['shadow_found']):5.0%}          "
              f"{share(nd2, lambda x: x['shadow_found'] and x['r_cons'] < 0.7):5.0%}      |  "
              f"{st.mean(x['pickscore'] for x in b):.2f}   | "
              + (f"{st.mean(kl):.4f}  {st.mean(loss):+.4f}" if kl else "-"))
        print(f"         |   ({len(lr)} images)                          | ({len(nd)} images, {len(nd2)} two-object)")


if __name__ == "__main__":
    main()
