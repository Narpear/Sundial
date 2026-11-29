"""Compare models on the same validation prompts and seeds (runs/<name>/<model>/, from sundial/train/modal_sft.py).

    python scripts/train/compare_models.py --name sft_v1_val

Writes runs/<name>/plots/:
  1_outcomes.png       where the shadow went, per model (share of the 192 prompts)
  2_change.png         per-prompt change vs the untrained model (same seed), with 95% bootstrap intervals
  3_examples_random_{1-4}.png   32 random prompts across models (the honest sample)
  3_examples_fixed.png / 3_examples_broke.png   prompts the final model got right / wrong that the untrained
                       model got wrong / right
  4_by_phrasing.png    correct / wrong side split by "light from ..." vs "shadow on ..." prompts
  5_nodir_outcomes.png, 5_nodir_examples_{random_1,random_2,gained,lost}.png   prompts without a direction
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_val import CLEAR, load, signed  # noqa: E402

MODELS = [("base", "Untrained"), ("check_v1", "RL only"), ("sft", "SFT"), ("rl_40", "SFT + RL\n(step 40)"),
          ("rl_80", "SFT + RL\n(step 80)")]
BLUE, ORANGE, GRAY_L, GRAY, INK, INK_2, GRID = "#257de0", "#f47230", "#cfcfcf", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK_2})


def outcome(row):
    o = signed(row)
    if o is None:
        return "no shadow"
    return "correct side" if o >= CLEAR else "wrong side" if o <= -CLEAR else "no clear side"


def examples(run, models, data, base, pick, path, what):
    """Rows = prompts, columns = models; frame colour = where SSIS put the shadow."""
    mans = {k: {m["id"]: m for m in map(json.loads, (run / k / "manifest.jsonl").open())} for k, _ in models}
    fig, axes = plt.subplots(len(pick), len(models), figsize=(2.6 * len(models) + 2.4, 2.7 * len(pick)), squeeze=False)
    for r, x in enumerate(pick):
        for c, (k, lab) in enumerate(models):
            ax = axes[r][c]
            ax.imshow(Image.open(run / k / mans[k][x]["path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            oc = outcome(data[k][x])
            col = {"correct side": BLUE, "wrong side": ORANGE}.get(oc, GRAY)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(3.5)
            ax.set_xlabel(oc, fontsize=9, color=col)
            if r == 0:
                ax.set_title(lab, fontsize=10.5)
        want = "shadow should be on the RIGHT" if base[x]["direction"] == "left" else "shadow should be on the LEFT"
        axes[r][0].text(-0.06, 0.5, textwrap.fill(base[x]["prompt"], 30) + f"\n\n{want}",
                        transform=axes[r][0].transAxes, ha="right", va="center", fontsize=8.5, color=INK)
    fig.suptitle(f"Same prompt and seed across models: {what}.\nFrame = where SSIS found the shadow: blue correct "
                 "side, orange wrong side, gray no clear side / no shadow.", x=0.01, y=1 - 0.12 / (2.7 * len(pick)),
                 ha="left", va="top", fontsize=10.5)
    fig.subplots_adjust(left=0.18, right=0.995, top=1 - 1.25 / (2.7 * len(pick)), bottom=0.01, wspace=0.05,
                        hspace=0.3)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def label(tag: str) -> str:
    """Display name for a model folder: base, sft, rl_<step>, or the tag itself."""
    known = dict(MODELS)
    if tag in known:
        return known[tag]
    if tag.startswith("rl_") and tag[3:].isdigit():
        return f"SFT + RL\n(step {tag[3:]})"
    return tag.replace("_", " ")


def nodir_outcome(row):
    o = row["offset"]
    if o is None:
        return "no shadow"
    return "shadow, leans right" if o >= CLEAR else "shadow, leans left" if o <= -CLEAR else "shadow, no clear side"


NODIR_CATS = [("shadow, no clear side", BLUE), ("shadow, leans left", "#7fb2ee"), ("shadow, leans right", "#0f4f99"),
              ("no shadow", ORANGE)]


def nodir_plots(run, models, out, rng):
    """Prompts without a direction (runs/<name>/nodir/<model>/): is there a shadow, and does it lean one way?"""
    nd = run / "nodir"
    models = [(k, lab) for k, lab in models if (nd / k / "scores.csv").exists()]
    if not models:
        return
    data = {k: load(nd / k) for k, _ in models}
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    n = len(keys)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (k, lab) in enumerate(models):
        left = 0
        for c, col in NODIR_CATS:
            v = sum(nodir_outcome(data[k][x]) == c for x in keys) / n * 100
            ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=2)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if col != "#7fb2ee" else INK)
            left += v
    ax.set_yticks(range(len(models)), [lab.replace("\n", " ") for _, lab in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of {n} validation prompts with no direction (all one object)")
    ax.set_title("No direction asked: is there a shadow, and does it lean one way?")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in NODIR_CATS],
              labels=[c for c, _ in NODIR_CATS], ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2),
              fontsize=9)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "5_nodir_outcomes.png", dpi=140)
    plt.close(fig)

    base = data["base"]
    final = models[-1][0]
    order = list(keys)
    rng.shuffle(order)
    gained = [x for x in order if base[x]["offset"] is None and data[final][x]["offset"] is not None]
    lost = [x for x in order if base[x]["offset"] is not None and data[final][x]["offset"] is None]
    pages = {"5_nodir_examples_random_1": (order[:8], "random prompts"),
             "5_nodir_examples_random_2": (order[8:16], "random prompts"),
             "5_nodir_examples_gained": (gained[:8], f"no shadow untrained, shadow after "
                                                     f"{models[-1][1].replace(chr(10), ' ')} ({len(gained)} prompts)"),
             "5_nodir_examples_lost": (lost[:8], f"shadow untrained, none after {models[-1][1].replace(chr(10), ' ')}"
                                                 f" ({len(lost)} prompts)")}
    prompts = {r["id"]: r for r in map(json.loads, (nd / "prompts.jsonl").open())}
    mans = {k: {m["id"]: m for m in map(json.loads, (nd / k / "manifest.jsonl").open())} for k, _ in models}
    for fname, (pick, what) in pages.items():
        if not pick:
            continue
        fig, axes = plt.subplots(len(pick), len(models), figsize=(2.6 * len(models) + 2.4, 2.7 * len(pick)),
                                 squeeze=False)
        for r, x in enumerate(pick):
            for c, (k, lab) in enumerate(models):
                ax = axes[r][c]
                ax.imshow(Image.open(nd / k / mans[k][x]["path"]))
                ax.set_xticks([])
                ax.set_yticks([])
                oc = nodir_outcome(data[k][x])
                col = ORANGE if oc == "no shadow" else BLUE
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(col)
                    sp.set_linewidth(3.5)
                ax.set_xlabel(oc, fontsize=9, color=col)
                if r == 0:
                    ax.set_title(lab, fontsize=10.5)
            kind = "familiar prompt" if prompts[x]["block"] == "id_nodir" else "unusual prompt"
            axes[r][0].text(-0.06, 0.5, textwrap.fill(data["base"][x]["prompt"], 30) + f"\n\n({kind})",
                            transform=axes[r][0].transAxes, ha="right", va="center", fontsize=8.5, color=INK)
        h = 2.7 * len(pick)
        fig.suptitle(f"No direction asked, same prompt and seed across models: {what}.\nFrame = what SSIS found: "
                     "blue a shadow, orange no shadow.", x=0.01, y=1 - 0.12 / h, ha="left", va="top", fontsize=10.5)
        fig.subplots_adjust(left=0.18, right=0.995, top=1 - 1.25 / h, bottom=0.01, wspace=0.05, hspace=0.3)
        fig.savefig(out / f"{fname}.png", dpi=100)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sft_v1_val", help="folder under runs/ (may be nested, e.g. main_v1/val)")
    ap.add_argument("--models", nargs="+", default=None,
                    help="model folders to compare, in order (default: the 27 Nov set); base must be first")
    a = ap.parse_args()
    run = Path("runs") / a.name
    out = run / "plots"
    out.mkdir(parents=True, exist_ok=True)
    chosen = [(t, label(t)) for t in a.models] if a.models else MODELS
    models = [(k, lab) for k, lab in chosen if (run / k / "scores.csv").exists()]
    data = {k: load(run / k) for k, _ in models}
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    n = len(keys)
    phr = {r["id"]: r.get("phrasing") for r in map(json.loads, (run / "prompts.jsonl").open())}

    # 1 outcomes: 100% stacked horizontal bars
    cats = [("correct side", BLUE), ("no clear side", GRAY_L), ("no shadow", GRAY), ("wrong side", ORANGE)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (k, lab) in enumerate(models):
        left = 0
        for c, col in cats:
            v = sum(outcome(data[k][x]) == c for x in keys) / n * 100
            ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=2)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if col in (BLUE, ORANGE, GRAY) else INK)
            left += v
    ax.set_yticks(range(len(models)), [lab.replace("\n", " ") for _, lab in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of {n} validation prompts that ask for a direction")
    ax.set_title("Where the shadow went")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats], labels=[c for c, _ in cats],
              ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2))
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "1_outcomes.png", dpi=140)
    plt.close(fig)

    # 2 paired change vs untrained, bootstrap CI
    rng = random.Random(0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvline(0, color=GRAY, lw=1)
    base = data["base"]
    rows = []
    for i, (k, lab) in enumerate(models[1:]):
        d = [(signed(data[k][x]) or 0.0) - (signed(base[x]) or 0.0) for x in keys]
        boots = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(4000))
        lo, hi, m = boots[100], boots[3899], st.mean(d)
        col = BLUE if lo > 0 else GRAY
        ax.plot([lo, hi], [i, i], color=col, lw=3, solid_capstyle="round")
        ax.plot(m, i, "o", color=col, ms=9, mec="white", mew=2)
        ax.text(hi + 0.005, i, f"{m:+.2f}", va="center", fontsize=9, color=INK)
        rows.append(lab)
    ax.set_yticks(range(len(rows)), [r.replace("\n", " ") for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Change in shadow position toward the correct side, vs untrained (object widths, same seeds)")
    ax.set_title("How much each model moved shadows the right way (95% interval)")
    ax.text(0.99, -0.32, "blue = interval above 0 (a real improvement)", transform=ax.transAxes, ha="right",
            fontsize=8.5, color=INK_2)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.savefig(out / "2_change.png", dpi=140)
    plt.close(fig)

    # 3 examples: random pages (the honest sample), plus prompts the final model fixed and broke
    final = models[-1][0]
    order = list(keys)
    rng.shuffle(order)
    pages = {f"3_examples_random_{i + 1}": (order[8 * i:8 * i + 8], "random prompts") for i in range(4)}
    fixed = [x for x in order if outcome(base[x]) != "correct side" and outcome(data[final][x]) == "correct side"]
    broke = [x for x in order if outcome(base[x]) == "correct side" and outcome(data[final][x]) != "correct side"]
    pages["3_examples_fixed"] = (fixed[:8], f"untrained not correct, {models[-1][1].replace(chr(10), ' ')} correct "
                                            f"({len(fixed)} such prompts; 8 shown)")
    pages["3_examples_broke"] = (broke[:8], f"untrained correct, {models[-1][1].replace(chr(10), ' ')} not correct "
                                            f"({len(broke)} such prompts; 8 shown)")
    for fname, (pick, what) in pages.items():
        examples(run, models, data, base, pick, out / f"{fname}.png", what)

    # 4 by phrasing
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, ph, title in zip(axes, ("light", "shadow"), ('"light from the left/right"', '"shadow on the left/right"')):
        sel = [x for x in keys if phr.get(x) == ph]
        xs = range(len(models))
        cor = [sum(outcome(data[k][x]) == "correct side" for x in sel) / len(sel) * 100 for k, _ in models]
        wr = [sum(outcome(data[k][x]) == "wrong side" for x in sel) / len(sel) * 100 for k, _ in models]
        ax.bar([i - 0.2 for i in xs], cor, width=0.38, color=BLUE, label="correct side")
        ax.bar([i + 0.2 for i in xs], wr, width=0.38, color=ORANGE, label="wrong side")
        for i, (c, w) in enumerate(zip(cor, wr)):
            ax.text(i - 0.2, c + 1, f"{c:.0f}", ha="center", fontsize=8.5, color=INK)
            ax.text(i + 0.2, w + 1, f"{w:.0f}", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(list(xs), [lab for _, lab in models], fontsize=8.5)
        ax.set_title(f"{title} prompts ({len(sel)})", fontsize=10)
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("% of prompts")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "4_by_phrasing.png", dpi=140)
    plt.close(fig)
    nodir_plots(run, chosen, out, random.Random(1))
    print(f"plots in {out}: 1_outcomes, 2_change, 3_examples_random_1-4, 3_examples_fixed, 3_examples_broke, "
          "4_by_phrasing, 5_nodir_*")


if __name__ == "__main__":
    main()
