"""Training and validation curves for every training run in the config (publication figures, PNG + PDF).

    python scripts/evaluation/eval_curves.py --config scripts/evaluation/final_eval.json

Config keys used:
  "training": [{"label": ..., "dir": "training/<run>"}]   per-run logs in the bundle: train_rewards.jsonl (one line
              per training image) and metrics.jsonl (per optimizer step, from Flow-GRPO)
  "curves":   [{"label": ..., "start": <val model id at step 0>, "steps": {"<step>": <val model id>}}]
  "curve_references": [{"id": <val model id>, "style": ":"}]   horizontal reference lines (e.g. the untrained model)
Writes <out>/curves/fig_training.{png,pdf} and fig_validation.{png,pdf}, plus curves.csv with every plotted point.

Training images come from Flow-GRPO's 10-step noisy sampler and 8 random prompts per epoch, so per-epoch values are
noisy: thin lines = each epoch, thick = moving average over --window epochs. Side outcomes use the evaluation rule
(SSIS, >= 0.3 object widths). Validation points are full evaluations (same prompts and seeds at every checkpoint).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.evaluation import bundle as B  # noqa: E402
from sundial.reward.direction import measured_offset  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#9b59b6", "#e1b12c", "#2d3436"]
GRID, INK_2, GRAY = "#e6e6e6", "#666666", "#8a8a8a"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlesize": 10, "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK_2,
                     "legend.frameon": False, "savefig.bbox": "tight"})


def smooth(ys, w):
    out = []
    for i in range(len(ys)):
        win = [y for y in ys[max(0, i - w + 1):i + 1] if y is not None]
        out.append(st.mean(win) if win else None)
    return out


def training_series(run: Path):
    """Per epoch: total reward, R_dir (prompts with a direction), shadow found, correct / wrong side; KL per step."""
    ep = defaultdict(list)
    tr = run / "train_rewards.jsonl"
    if tr.exists():
        for l in tr.open():
            x = json.loads(l)
            ep[x["batch"] // 8].append(x)                  # 8 batches of 8 images = one epoch = 2 optimizer steps
    rows = []
    for e in sorted(ep):
        xs = ep[e]
        d = [x for x in xs if x.get("direction") in ("left", "right")]
        sides = []
        for x in d:
            if "pairs" not in x:
                continue
            o = measured_offset(x["pairs"], x.get("mirror_pairs"), x["hw"][1])
            s = None if o is None else (o if x["direction"] == "left" else -o)
            sides.append("none" if s is None else "ok" if s >= B.CLEAR else "bad" if s <= -B.CLEAR else "mid")
        mean = lambda v: st.mean(v) if v else None  # noqa: E731
        rows.append({"step": 2 * (e + 1),
                     "reward": mean([x["reward"] for x in xs if x.get("reward") is not None]),
                     "r_dir": mean([x["r_dir"] for x in d if x.get("r_dir") is not None]),
                     "shadow_found": mean([float(bool(x["shadow_found"])) for x in xs if "shadow_found" in x]),
                     "correct": (100 * sides.count("ok") / len(sides)) if sides else None,
                     "wrong": (100 * sides.count("bad") / len(sides)) if sides else None})
    kl = defaultdict(list)
    if (run / "metrics.jsonl").exists():
        for m in map(json.loads, (run / "metrics.jsonl").open()):
            if "kl_loss" in m and m.get("step") is not None:
                kl[m["step"]].append(m["kl_loss"])
    return rows, sorted((s, st.mean(v)) for s, v in kl.items())


def save(fig, path: Path):
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("scripts/evaluation/final_eval.json"))
    ap.add_argument("--window", type=int, default=10)
    a = ap.parse_args()
    cfg = B.load_config(a.config)
    out = cfg["out"] / "curves"
    out.mkdir(parents=True, exist_ok=True)
    points = []

    # ---- training
    runs = [r for r in cfg.get("training", []) if (cfg["root"] / r["dir"]).exists()]
    if runs:
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
        panels = [("reward", "Total reward", None), ("r_dir", "R_dir (prompts with a direction)", None),
                  ("shadow_found", "Shadow found (gate passed)", None), ("correct", "Correct side (training images)",
                                                                         "% of images"),
                  ("wrong", "Wrong side (training images)", "% of images")]
        for j, r in enumerate(runs):
            col = r.get("color", PALETTE[j % len(PALETTE)])
            rows, kl = training_series(cfg["root"] / r["dir"])
            xs = [x["step"] for x in rows]
            for ax, (key, title, yl) in zip(axes.flat, panels):
                ys = [x[key] for x in rows]
                if all(y is None for y in ys):
                    continue
                ax.plot(xs, ys, color=col, lw=0.6, alpha=0.3)
                ax.plot(xs, smooth(ys, a.window), color=col, lw=2, label=r["label"])
                ax.set_title(title)
                if yl:
                    ax.set_ylabel(yl)
            if kl:
                axes.flat[5].plot([s for s, _ in kl], [v for _, v in kl], color=col, lw=1.2, label=r["label"])
            for x in rows:
                points.append({"figure": "training", "run": r["label"], **x})
        axes.flat[5].set_title("KL from the starting model")
        for ax in axes.flat:
            ax.set_xlabel("RL steps")
            ax.grid(axis="y", color=GRID)
        axes.flat[0].legend(fontsize=8.5)
        fig.suptitle(f"Training (thin: each epoch, 64 images of 8 random prompts; thick: {a.window}-epoch average)",
                     x=0.01, ha="left", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        save(fig, out / "fig_training")

    # ---- validation
    curves = cfg.get("curves", [])
    if curves:
        metrics = [("ssis_correct", "Correct side (SSIS)", "% of images", 100),
                   ("ssis_wrong", "Wrong side (SSIS)", "% of images", 100),
                   ("ssis_shift", "Shift toward the correct side (SSIS)", "object widths", 1),
                   ("pickscore", "Image quality (PickScore)", "mean PickScore", 1)]
        vlm_any = False
        series = []
        for j, cv in enumerate(curves):
            pts = [(0, cv["start"])] + sorted((int(s), mid) for s, mid in cv["steps"].items())
            ms = [(s, B.Model(cfg["root"], "val", mid)) for s, mid in pts]
            ms = [(s, m) for s, m in ms if m.ok()]
            vlm_any |= any(m.has("vlm_correct") for _, m in ms)
            series.append((cv, cv.get("color", PALETTE[j % len(PALETTE)]), ms))
        if vlm_any:
            metrics.insert(2, ("vlm_correct", "Correct side (VLM)", "% of images", 100))
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3.4))
        for cv, col, ms in series:
            xs = [s for s, _ in ms]
            for ax, (mid, title, yl, k) in zip(axes, metrics):
                ys = [None if not m.has(mid) else k * B.rate(m, mid, set(m.d)) for _, m in ms]
                if mid == "pickscore":   # all images, with and without a direction, as in the tables
                    ys = []
                    for _, m in ms:
                        pv = [v["pickscore"] for v in list(m.m.values()) + list(m.nm.values())
                              if v.get("pickscore") is not None]
                        ys.append(st.mean(pv) if pv else None)
                ax.plot(xs, ys, marker="o", ms=4.5, lw=2, color=col, label=cv["label"])
                ax.set_title(title)
                ax.set_ylabel(yl)
                for x, y in zip(xs, ys):
                    points.append({"figure": "validation", "run": cv["label"], "step": x, mid: y})
        for ref in cfg.get("curve_references", []):
            m = B.Model(cfg["root"], "val", ref["id"])
            if not m.ok():
                continue
            for ax, (mid, _, _, k) in zip(axes, metrics):
                if mid == "pickscore":
                    pv = [v["pickscore"] for v in list(m.m.values()) + list(m.nm.values()) if v.get("pickscore")]
                    y = st.mean(pv) if pv else None
                else:
                    y = k * B.rate(m, mid, set(m.d)) if m.has(mid) else None
                if y is not None:
                    ax.axhline(y, color=GRAY, lw=1, ls=ref.get("style", ":"))
            axes[0].text(1.0, 0.02, f"{ref.get('label', 'dotted: ' + ref['id'])}", transform=axes[0].transAxes,
                         ha="right", fontsize=8, color=INK_2)
        for ax in axes:
            ax.set_xlabel("RL steps (0 = start of RL)")
            ax.grid(axis="y", color=GRID)
        axes[0].legend(fontsize=8.5)
        fig.suptitle("Validation (240 prompts, same prompts and seeds at every checkpoint)", x=0.01, ha="left",
                     fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        save(fig, out / "fig_validation")

    if points:
        keys = sorted({k for p in points for k in p}, key=lambda k: (k not in ("figure", "run", "step"), k))
        with (out / "curves.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(points)
    print(f"curves -> {out}")


if __name__ == "__main__":
    main()
