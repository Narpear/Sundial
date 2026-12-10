"""Plots for one training run: validation curves, validation by category, before/after images, training curves.

    python scripts/train/plot_run.py --name check_v1

Reads runs/<name>/ (as written by `modal_train.py --step fetch`): eval/step_*/scores.csv + manifest.jsonl +
images/, metrics.jsonl, train_rewards.jsonl. Writes runs/<name>/plots/{1_validation, 2_by_category,
3_before_after, 4_training}.png.

"Correct side" = the shadow sits on the side the prompt's light implies, by more than 0.1 object widths
(scripts/evaluation/evaluate_run.py, the same rule as for the baselines).
"""
from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

# reference palette (categorical slots 1-3, validated as a set) + neutrals
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY_LIGHT, GRAY_DARK = "#b8b8b8", "#4d4d4d"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOME = {"correct": ("Correct side", BLUE), "wrong": ("Wrong side", ORANGE),
           "no_side": ("No clear side", GRAY_LIGHT), "no_shadow": ("No shadow", GRAY_DARK)}
CATEGORY = {  # val blocks, in display order
    "id_single": "Seen kinds, 1 object", "id_pairs": "Seen kinds, 2 objects",
    "new_object": "New object", "new_scene": "New scene", "new_source": "New light source",
    "new_wording": "New wording", "all_new": "All new", "ood_pairs": "New kinds, 2 objects",
    "id_nodir": "Seen kinds", "ood_nodir": "New kinds"}
NODIR = ("id_nodir", "ood_nodir")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 2,
})


def load(run: Path):
    steps = []
    for d in sorted((run / "eval").glob("step_*")):
        if not (d / "scores.csv").exists():
            raise SystemExit(f"{d}: no scores.csv; run scripts/evaluation/evaluate_run.py --results {run}/eval")
        man = {json.loads(l)["image_id"]: json.loads(l) for l in (d / "manifest.jsonl").open()}
        rows = {}
        for r in csv.DictReader((d / "scores.csv").open()):
            r["block"] = man[r["image_id"]]["block"]
            r["path"] = d / man[r["image_id"]]["path"]
            rows[r["image_id"]] = r
        steps.append((int(d.name.split("_")[1]), rows))
    metrics = [json.loads(l) for l in (run / "metrics.jsonl").open()] if (run / "metrics.jsonl").exists() else []
    return steps, metrics


def pct(rows, f):
    return 100 * sum(1 for r in rows if f(r)) / len(rows) if rows else float("nan")


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.plot([x], [y], "o", color=color, ms=5)


# ------------------------------------------------------------------------------------------ 1
def fig_validation(steps, metrics, out):
    xs = [s for s, _ in steps]
    lr = [[r for r in rows.values() if r["target"]] for _, rows in steps]
    nd = [[r for r in rows.values() if not r["target"]] for _, rows in steps]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})

    ax = axes[0]
    for key in ("correct", "wrong", "no_shadow"):
        name, color = OUTCOME[key]
        ys = [pct(r, lambda x, k=key: x["outcome"] == k) for r in lr]
        ax.plot(xs, ys, color=color, marker="o", ms=4)
        end_label(ax, xs[-1], ys[-1], name, color)
    ax.set_title(f"Prompts with a direction ({len(lr[0])} images)")
    ax.set_ylabel("% of images")
    ax.set_ylim(0, 100)

    ax = axes[1]
    ys = [pct(r, lambda x: x["outcome"] != "no_shadow") for r in nd]
    ax.plot(xs, ys, color=AQUA, marker="o", ms=4)
    ax.set_title(f"No-direction prompts ({len(nd[0])} images)")
    ax.set_ylabel("% of images with a shadow")
    ax.set_ylim(0, 100)

    ax = axes[2]
    ev = {m["step"]: m["eval_reward_pickscore"] for m in metrics if "eval_reward_pickscore" in m}
    px = [s for s in xs if s in ev]
    ax.plot(px, [ev[s] for s in px], color=GRAY_DARK, marker="o", ms=4)
    lo, hi = min(ev[s] for s in px), max(ev[s] for s in px)
    ax.set_ylim(lo - 1, hi + 1)
    ax.set_title("Image quality (all images)")
    ax.set_ylabel("PickScore (higher = better)")

    for ax in axes:
        ax.set_xlabel("Training steps")
        ax.set_xticks(xs)
        ax.margins(x=0.04)
    axes[0].set_xlim(xs[0] - 3, xs[-1] + 24)   # room for end labels
    fig.suptitle("Validation: the same prompts and seeds at every checkpoint", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ 2
def fig_by_category(steps, out):
    xs = [s for s, _ in steps]
    dirs = [b for b in CATEGORY if b not in NODIR]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(1.0 * len(xs) + 3.6, 7.2),
                                 gridspec_kw={"height_ratios": [len(dirs), len(NODIR) + 0.4]})

    def table(ax, blocks, ok, title):
        data, text = [], []
        for b in blocks:
            row, trow = [], []
            for _, rows in steps:
                rs = [r for r in rows.values() if r["block"] == b]
                k = sum(1 for r in rs if ok(r))
                row.append(k / len(rs) if rs else 0)
                trow.append(f"{k}/{len(rs)}")
            data.append(row)
            text.append(trow)
        ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, trow in enumerate(text):
            for j, t in enumerate(trow):
                ax.text(j, i, t, ha="center", va="center", fontsize=9,
                        color="white" if data[i][j] > 0.6 else INK)
        ax.set_yticks(range(len(blocks)), [CATEGORY[b] for b in blocks])
        ax.set_xticks(range(len(xs)), [str(s) for s in xs])
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title)

    table(a1, dirs, lambda r: r["outcome"] == "correct", "Prompts with a direction: images with the shadow on the correct side")
    table(a2, list(NODIR), lambda r: r["outcome"] != "no_shadow", "No-direction prompts: images with a shadow")
    a2.set_xlabel("Training steps")
    fig.suptitle("Validation by category", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ 3
RANK = {"correct": 3, "no_side": 1, "no_shadow": 0, "wrong": 0}


def fig_before_after(steps, out, after_step=None):
    s0, before = steps[0]
    s1, after = next(((s, r) for s, r in steps if s == after_step), steps[-1])
    ids = list(before)
    lr = [i for i in ids if before[i]["target"]]

    def change(i):
        a, b = RANK[before[i]["outcome"]], RANK[after[i]["outcome"]]
        return 0 if b > a else (2 if b < a else 1)   # better, same, worse
    order = sorted(lr, key=lambda i: (change(i), before[i]["block"])) + [i for i in ids if not before[i]["target"]]

    per_row, tile = 5, 1.75
    nrows = -(-len(order) // per_row)
    row_h, head = tile + 0.75, 1.0
    height = nrows * row_h + head
    fig = plt.figure(figsize=(per_row * 2 * tile + 0.8, height))
    gs = fig.add_gridspec(nrows, per_row * 2, wspace=0.04, hspace=0.62, left=0.01, right=0.99,
                          top=1 - head / height, bottom=0.004)
    for k, i in enumerate(order):
        rr, cc = divmod(k, per_row)
        for j, (rows, step) in enumerate(((before, s0), (after, s1))):
            ax = fig.add_subplot(gs[rr, 2 * cc + j])
            ax.imshow(Image.open(rows[i]["path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            oc = rows[i]["outcome"] if rows[i]["target"] else ("no_shadow" if rows[i]["outcome"] == "no_shadow" else "shadow")
            name, color = OUTCOME.get(oc, ("Shadow", AQUA))
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(color)
                s.set_linewidth(4)
            ax.set_xlabel(f"step {step}: {name.lower()}", fontsize=7.5, color=INK, labelpad=2)
            if j == 0:
                tag = {0: "  [better]", 2: "  [worse]"}.get(change(i), "") if rows[i]["target"] else ""
                txt = textwrap.fill(textwrap.shorten(before[i]["prompt"], 84, placeholder="..."), 46)
                ax.text(0.0, 1.04, txt + tag, transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=7.5, color=INK, linespacing=1.1)
    handles = [Patch(facecolor="white", edgecolor=c, linewidth=3, label=n) for n, c in OUTCOME.values()]
    handles.append(Patch(facecolor="white", edgecolor=AQUA, linewidth=3, label="Shadow (no-direction prompt)"))
    fig.text(0.01, 1 - 0.18 / height, f"Before (step {s0}) and after (step {s1}): same prompt, same seed",
             ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.48 / height, "Order: better, unchanged, worse, then no-direction prompts. Border = outcome:",
             ha="left", va="top", fontsize=9.5, color=INK_2)
    fig.legend(handles=handles, loc="upper left", ncol=5, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.36, 1 - 0.40 / height), handlelength=1.6)
    fig.savefig(out, dpi=80)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ 4
def fig_training(run, metrics, out, images_per_epoch=64, block_epochs=4):
    rows = [json.loads(l) for l in (run / "train_rewards.jsonl").open()]
    per = images_per_epoch * block_epochs
    xs, reward, correct, noshadow = [], [], [], []
    for i in range(0, len(rows) - per + 1, per):
        b = rows[i:i + per]
        lr = [x for x in b if x["direction"]]
        xs.append((i + per / 2) / images_per_epoch * 2)   # optimizer steps (2 per epoch), block centre
        reward.append(sum(x["reward"] for x in b) / len(b))
        correct.append(pct(lr, lambda x: x["r_dir"] is not None and x["r_dir"] * 0.15 > 0.1))
        noshadow.append(pct(lr, lambda x: not x["shadow_found"]))
    kl = [(m["step"], m["kl_loss"]) for m in metrics if "kl_loss" in m]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.plot(xs, reward, color=GRAY_DARK, marker="o", ms=4)
    ax.set_title("Average reward")
    ax.set_ylabel("reward")
    ax = axes[1]
    for ys, (name, color) in ((correct, OUTCOME["correct"]), (noshadow, OUTCOME["no_shadow"])):
        ax.plot(xs, ys, color=color, marker="o", ms=4)
        end_label(ax, xs[-1], ys[-1], name, color)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, xs[-1] + 22)
    ax.set_title("Prompts with a direction")
    ax.set_ylabel("% of images")
    ax = axes[2]
    if kl:
        ax.plot([s for s, _ in kl], [v for _, v in kl], color=GRAY_DARK, lw=1.2)
    ax.set_title("Change from the original model (KL)")
    ax.set_ylabel("KL")
    for ax in axes:
        ax.set_xlabel("Training steps")
    fig.suptitle(f"Training images (each point = {block_epochs * 2} steps, {per} images; new prompts every round)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="check_v1")
    ap.add_argument("--after", type=int, default=None, help="checkpoint for the 'after' images (default: last)")
    ap.add_argument("--images-per-epoch", type=int, default=64)
    a = ap.parse_args()
    run = Path("runs") / a.name
    out = run / "plots"
    out.mkdir(exist_ok=True)
    steps, metrics = load(run)
    fig_validation(steps, metrics, out / "1_validation.png")
    fig_by_category(steps, out / "2_by_category.png")
    fig_before_after(steps, out / "3_before_after.png", a.after)
    if (run / "train_rewards.jsonl").exists():
        fig_training(run, metrics, out / "4_training.png", a.images_per_epoch)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
