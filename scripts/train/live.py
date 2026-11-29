"""Follow a training run, one line per optimizer step (reads metrics.jsonl and train_rewards.jsonl).

    python3 scripts/train/live.py rlsft_v3            # on the training machine; Ctrl+C stops watching only
    python3 scripts/train/live.py rlsft_v3 --once      # print and exit

Standard library only. Shows: step, minutes per step, average reward, % of training images with a shadow, with the
shadow on the correct side / wrong side (prompts with a direction), KL, policy loss, clip fraction, GPU memory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

CLEAR = 0.3


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.reward.direction import measured_offset  # noqa: E402  (pure Python)


def _offset_side(row):
    """For a prompt with a direction: +1 shadow clearly (>= 0.3 object widths) on the correct side, -1 clearly on
    the wrong side, 0 otherwise (same rule as the evaluations). None for prompts without a direction."""
    if row.get("direction") not in ("left", "right"):
        return None
    o = measured_offset(row.get("pairs", []), row.get("mirror_pairs"), row["hw"][1])
    if o is None or abs(o) < CLEAR:
        return 0
    return 1 if (o > 0) == (row["direction"] == "left") else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--work", default=os.environ.get("SUNDIAL_WORK", str(Path.home() / "work")))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=int, default=30, help="seconds between refreshes")
    a = ap.parse_args()
    run = Path(a.work) / "runs" / a.name
    shown = set()
    print(f"{'step':>5} {'min/step':>8} {'reward':>7} {'shadow':>7} {'correct':>8} {'wrong':>6} {'KL':>9} "
          f"{'pol.loss':>9} {'clip':>6} {'GPU GB':>7}")
    while True:
        rows = [json.loads(l) for l in (run / "metrics.jsonl").open()] if (run / "metrics.jsonl").exists() else []
        imgs = defaultdict(list)    # 64 training images per epoch = 2 optimizer steps; batches of 8
        if (run / "train_rewards.jsonl").exists():
            for l in (run / "train_rewards.jsonl").open():
                x = json.loads(l)
                imgs[x["batch"] // 8].append(x)
        gpu = ""
        if (run / "gpu.csv").exists():
            for line in reversed((run / "gpu.csv").read_text().strip().splitlines()):
                try:
                    gpu = f"{int(line.split(',')[1].split()[0]) / 1024:.1f}"
                    break
                except (IndexError, ValueError):
                    continue
        train = [r for r in rows if "kl_loss" in r]
        prev_t = None
        for r in train:
            st = r["step"]
            dt = "" if prev_t is None or "time" not in r else f"{(r['time'] - prev_t) / 60:.1f}"
            prev_t = r.get("time", prev_t)
            if st in shown:
                continue
            shown.add(st)
            ep = imgs.get(st // 2, [])   # steps 2e and 2e+1 = the two updates of epoch e
            sides = [s for s in map(_offset_side, ep) if s is not None]
            dirn = [x for x in ep if x.get("direction") in ("left", "right")]
            pct = lambda n, d: f"{100 * n / d:.0f}%" if d else "-"
            rew = sum(x["reward"] for x in ep) / len(ep) if ep else float("nan")
            print(f"{st:>5} {dt:>8} {rew:>7.3f} "
                  f"{pct(sum(bool(x.get('shadow_found')) for x in ep), len(ep)):>7} "
                  f"{pct(sides.count(1), len(dirn)):>8} {pct(sides.count(-1), len(dirn)):>6} "
                  f"{r['kl_loss']:>9.5f} {r.get('policy_loss', float('nan')):>9.4f} "
                  f"{r.get('clipfrac', float('nan')):>6.2f} {gpu:>7}", flush=True)
        for r in rows:
            if any(k.startswith("eval_reward") for k in r) and ("eval", r["step"]) not in shown:
                shown.add(("eval", r["step"]))
                print(f"  [validation at step {r['step']}] reward {r.get('eval_reward_avg', float('nan')):.3f}, "
                      f"shadow found {100 * r.get('eval_reward_shadow_found', float('nan')):.0f}%, "
                      f"PickScore {r.get('eval_reward_pickscore', float('nan')):.2f}", flush=True)
        if a.once:
            return
        time.sleep(a.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
