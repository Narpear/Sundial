"""Training curves of an RL run, from the per-image training log (exact, no Flow-GRPO averaging quirks).

    python scripts/train/train_curves.py --name rlsft_v3

Reads runs/<name>/train_rewards.jsonl (every training image: reward and its parts, SSIS pairs) and metrics.jsonl
(KL). Training images come from Flow-GRPO's 10-step noisy sampler and 8 random prompts per epoch, so each epoch is
noisy: thin lines = per epoch, thick lines = moving average over --window epochs. Side outcomes use the evaluation
rule (shadow at least 0.3 object widths to one side). Writes runs/<name>/plots/training_curves.png.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.reward.direction import measured_offset  # noqa: E402

BLUE, ORANGE, AQUA, GRAY, INK_2, GRID = "#257de0", "#f47230", "#00b894", "#4d4d4d", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK_2})
CLEAR = 0.3


def smooth(ys, w):
    out = []
    for i in range(len(ys)):
        win = [y for y in ys[max(0, i - w + 1):i + 1] if y is not None]
        out.append(st.mean(win) if win else None)
    return out


def line(ax, xs, ys, color, label, w):
    ax.plot(xs, ys, color=color, lw=0.8, alpha=0.35)
    ax.plot(xs, smooth(ys, w), color=color, lw=2.2, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--window", type=int, default=10, help="epochs in the moving average")
    a = ap.parse_args()
    run = Path("runs") / a.name
    ep = defaultdict(list)
    for l in (run / "train_rewards.jsonl").open():
        x = json.loads(l)
        ep[x["batch"] // 8].append(x)       # 8 batches of 8 images per epoch
    epochs = sorted(ep)
    xs = [2 * (e + 1) for e in epochs]        # optimizer steps at the end of each epoch

    def mean_of(rows, f):
        vals = [f(r) for r in rows]
        vals = [v for v in vals if v is not None]
        return st.mean(vals) if vals else None

    def side(r):
        o = measured_offset(r["pairs"], r["mirror_pairs"], r["hw"][1])
        if o is None:
            return "none"
        if abs(o) < CLEAR:
            return "mid"
        return "ok" if (o > 0) == (r["direction"] == "left") else "bad"

    reward, rdir, rpref, rcons, found, ok, bad, none = ([] for _ in range(8))
    for e in epochs:
        rows = ep[e]
        d = [r for r in rows if r["direction"] in ("left", "right")]
        two = [r for r in rows if r["n_objects"] == 2]
        s = [side(r) for r in d]
        reward.append(mean_of(rows, lambda r: r["reward"]))
        rdir.append(mean_of(d, lambda r: r["r_dir"]))
        rpref.append(mean_of(rows, lambda r: r["r_pref"]))
        rcons.append(mean_of(two, lambda r: r["r_cons"]))
        found.append(mean_of(rows, lambda r: float(r["shadow_found"])))
        ok.append(100 * s.count("ok") / len(s) if s else None)
        bad.append(100 * s.count("bad") / len(s) if s else None)
        none.append(100 * s.count("none") / len(s) if s else None)
    kl = defaultdict(list)
    for m in map(json.loads, (run / "metrics.jsonl").open()):
        if "kl_loss" in m:
            kl[m["step"] // 2].append(m["kl_loss"])
    klx = [2 * (e + 1) for e in sorted(kl)]
    kly = [st.mean(kl[e]) for e in sorted(kl)]

    w = a.window
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    ax = axes[0][0]
    line(ax, xs, reward, GRAY, "total reward", w)
    ax.set_title("Total reward (all training images)")
    ax.set_ylabel("reward")
    ax = axes[0][1]
    line(ax, xs, rdir, BLUE, "R_dir (prompts with a direction)", w)
    line(ax, xs, rcons, AQUA, "R_cons (two-object prompts)", w)
    line(ax, xs, rpref, ORANGE, "R_pref (PickScore, z-scored)", w)
    line(ax, xs, found, GRAY, "shadow found (gate passed)", w)
    ax.set_title("Reward components (unweighted)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax = axes[1][0]
    line(ax, xs, ok, BLUE, "correct side", w)
    line(ax, xs, bad, ORANGE, "wrong side", w)
    line(ax, xs, none, GRAY, "no shadow", w)
    ax.set_title("Training images with a direction")
    ax.set_ylabel("% of images")
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1][1]
    ax.plot(klx, kly, color=GRAY, lw=1.4)
    ax.set_title("KL from the starting (SFT) model")
    ax.set_ylabel("KL")
    for ax in axes.flat:
        ax.set_xlabel("RL steps")
        ax.grid(axis="y", color=GRID)
    fig.suptitle(f"Training curves: {a.name} (thin = each epoch, 64 images from 8 random prompts; thick = "
                 f"{w}-epoch moving average)", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    out = run / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training_curves.png", dpi=140)
    plt.close(fig)
    first, last = slice(0, w), slice(-w, None)
    for name, ys in (("correct side %", ok), ("wrong side %", bad), ("R_dir", rdir), ("shadow found", found),
                     ("R_pref", rpref), ("total reward", reward)):
        print(f"{name:15s} first {w} epochs {st.mean(ys[first]):+.3f}   last {w} epochs {st.mean(ys[last]):+.3f}")
    print(f"-> {out / 'training_curves.png'}")


if __name__ == "__main__":
    main()
