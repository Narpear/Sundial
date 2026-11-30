"""Validation curve of an RL run: every checkpoint on the 192 validation prompts with a direction (same seeds).

    python scripts/train/val_curve.py --out runs/rlsft_v3_val --base runs/sft_v1_val/base \\
        --sft runs/rlsft_v3_val/sft_v2_step600 --step 50=runs/rlsft_v3_val/rl_50 --step 100=runs/rlsft_v3_val/rl_100

Each folder is an evaluation written by scripts/train/eval_val.py (or the Modal evaluation): manifest.jsonl +
scores.csv. Prints a table (correct / wrong side, correct among sideways, gap, paired change vs SFT with a one-sided
sign-flip p) and writes <out>/plots/val_curve.png. Step 0 = the SFT model (where RL starts).
"""
from __future__ import annotations

import argparse
import random
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_val import load, sign_flip_p, signed, summary  # noqa: E402

BLUE, ORANGE, GRAY, INK_2, GRID = "#257de0", "#f47230", "#8a8a8a", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK_2})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", type=Path, help="the untrained model's evaluation (reference line)")
    ap.add_argument("--sft", required=True, type=Path, help="the SFT model's evaluation (= step 0)")
    ap.add_argument("--step", action="append", default=[], help="STEP=FOLDER, repeatable")
    a = ap.parse_args()
    sft = load(a.sft)
    pts = [(0, a.sft)] + sorted((int(s.split("=", 1)[0]), Path(s.split("=", 1)[1])) for s in a.step)
    base = load(a.base) if a.base else None
    rows = []
    print(f"{'step':>5} {'correct':>8} {'wrong':>6} {'corr|side':>9} {'sideways':>9} {'gap':>6} "
          f"{'vs SFT':>7} {'p':>7}")
    if base:
        b = summary(base)
        print(f"{'base':>5} {b['correct']:>8.0%} {b['wrong']:>6.0%} {b['correct_of_sideways']:>9.0%} "
              f"{b['sideways']:>9.0%} {b['gap']:>+6.2f}")
    for step, folder in pts:
        d = load(folder)
        s = summary(d)
        keys = sorted(set(d) & set(sft))
        diffs = [(signed(d[k]) or 0.0) - (signed(sft[k]) or 0.0) for k in keys]
        ch = st.mean(diffs)
        p = sign_flip_p(diffs, reps=5000) if step else float("nan")
        rows.append((step, s))
        print(f"{step:>5} {s['correct']:>8.0%} {s['wrong']:>6.0%} {s['correct_of_sideways']:>9.0%} "
              f"{s['sideways']:>9.0%} {s['gap']:>+6.2f} {ch:>+7.3f} {p:>7.3f}")
    out = a.out / "plots"
    out.mkdir(parents=True, exist_ok=True)
    xs = [x for x, _ in rows]

    def extra(folder):
        """No-direction shadow rate (folder/../nodir/<name>) and mean PickScore over all images, if available."""
        nd = folder.parent / "nodir" / folder.name
        ndd = load(nd) if (nd / "scores.csv").exists() else {}
        found = sum(r["offset"] is not None for r in ndd.values()) / len(ndd) if ndd else None
        ps = [r["pickscore"] for d in (load(folder), ndd) for r in d.values() if r.get("pickscore") is not None]
        return found, (st.mean(ps) if ps else None)

    ex = [extra(f) for _, f in pts]
    base_ex = extra(a.base) if a.base else (None, None)
    n_panels = 2 + any(e[0] is not None for e in ex) + any(e[1] is not None for e in ex)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 3.8))
    ax = axes[0]
    ax.plot(xs, [100 * s["correct"] for _, s in rows], color=BLUE, marker="o", lw=2.2, label="correct side")
    ax.plot(xs, [100 * s["wrong"] for _, s in rows], color=ORANGE, marker="o", lw=2.2, label="wrong side")
    if base:
        b = summary(base)
        ax.axhline(100 * b["correct"], color=BLUE, lw=1, ls=":")
        ax.axhline(100 * b["wrong"], color=ORANGE, lw=1, ls=":")
        ax.text(xs[-1], 100 * b["correct"] + 0.8, "untrained", color=INK_2, fontsize=8, ha="right")
    ax.set_xlabel("RL steps (0 = SFT model)")
    ax.set_ylabel("% of 192 validation prompts")
    ax.set_title("Where the shadow went")
    ax.legend(frameon=False)
    ax.grid(axis="y", color=GRID)
    ax = axes[1]
    ax.plot(xs, [s["gap"] for _, s in rows], color=BLUE, marker="o", lw=2.2)
    if base:
        ax.axhline(summary(base)["gap"], color=GRAY, lw=1, ls=":")
    ax.set_xlabel("RL steps (0 = SFT model)")
    ax.set_ylabel("object widths")
    ax.set_title("Gap: 'from the left' minus 'from the right'")
    ax.grid(axis="y", color=GRID)
    k = 2
    if any(e[0] is not None for e in ex):
        ax = axes[k]
        k += 1
        ax.plot(xs, [100 * e[0] for e in ex], color="#00b894", marker="o", lw=2.2)
        if base_ex[0] is not None:
            ax.axhline(100 * base_ex[0], color=GRAY, lw=1, ls=":")
        ax.set_ylim(0, 100)
        ax.set_xlabel("RL steps (0 = SFT model)")
        ax.set_ylabel("% with a shadow")
        ax.set_title("No direction asked (48 prompts)")
        ax.grid(axis="y", color=GRID)
    if any(e[1] is not None for e in ex):
        ax = axes[k]
        ax.plot(xs, [e[1] for e in ex], color=INK_2, marker="o", lw=2.2)
        if base_ex[1] is not None:
            ax.axhline(base_ex[1], color=GRAY, lw=1, ls=":")
        ax.set_xlabel("RL steps (0 = SFT model)")
        ax.set_ylabel("mean PickScore")
        mid = base_ex[1] if base_ex[1] is not None else ex[0][1]
        ax.set_ylim(mid - 0.5, mid + 0.5)   # fixed scale: differences under ~0.1 are small
        ax.set_title("Image quality (all 240 prompts)")
        ax.grid(axis="y", color=GRID)
    fig.text(0.995, 0.01, "dotted = untrained model", ha="right", fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(out / "val_curve.png", dpi=140)
    plt.close(fig)
    print(f"-> {out / 'val_curve.png'}")


if __name__ == "__main__":
    main()
