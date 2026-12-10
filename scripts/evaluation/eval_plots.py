"""Summary figures comparing the models on the test set (PNG + PDF), from the same data as eval_tables.py.

    python scripts/evaluation/eval_plots.py --config scripts/evaluation/final_eval.json

Writes <out>/plots/:
  fig_outcomes   where the shadow ends up, per model: correct side / no clear side / no shadow / wrong side.
                 One panel per judge (SSIS; the VLM once scored).
  fig_forest     paired improvement over the reference model (first in the config) with 95% bootstrap intervals,
                 one panel per measure: SSIS shift, VLM light score, PickScore. Stars: sign-flip p (Holm-adjusted
                 within the panel) < 0.05 *, < 0.01 **, < 0.001 ***.
  fig_subsets    correct-side rate (SSIS, and VLM when scored) on each subset of the test set: Overall, ID, OOD
                 and every block, one line of dots per model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.evaluation import bundle as B  # noqa: E402

PALETTE = ["#8a8a8a", "#c0a062", "#f4a259", "#f47230", "#7fb3ea", "#257de0", "#00b894", "#9b59b6"]
OUT_COL = {"correct side": "#257de0", "no clear side": "#cfcfcf", "no shadow": "#efefef", "wrong side": "#f47230"}
GRID, INK_2 = "#e6e6e6", "#666666"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlesize": 10, "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK_2,
                     "legend.frameon": False, "savefig.bbox": "tight"})


def save(fig, path: Path):
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


def outcomes(m: B.Model, judge: str, keys):
    n = len(keys)
    c = sum(m.m[k][f"{judge}_correct"] for k in keys) / n
    w = sum(m.m[k][f"{judge}_wrong"] for k in keys) / n
    found = sum(m.m[k][f"{judge}_found"] for k in keys) / n
    return {"correct side": c, "no clear side": found - c - w, "no shadow": 1 - found, "wrong side": w}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("scripts/evaluation/final_eval.json"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--reps", type=int, default=20000)
    a = ap.parse_args()
    cfg = B.load_config(a.config)
    models = B.load_models(cfg, a.split, quiet=True)
    meta = B.load_meta(a.split)
    subs = B.subsets(meta, set().union(*(m.d.keys() for m in models)))
    out = cfg["out"] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    judges = [j for j in ("ssis", "vlm") if any(m.has(f"{j}_correct") for m in models)]
    names = {"ssis": "SSIS (shadow detector)", "vlm": "VLM judge (Qwen2.5-VL-7B)"}

    # ---- outcomes
    fig, axes = plt.subplots(1, len(judges), figsize=(5.6 * len(judges), 0.48 * len(models) + 1.3), squeeze=False)
    for ax, j in zip(axes[0], judges):
        ms = [m for m in models if m.has(f"{j}_correct")]
        for i, m in enumerate(ms):
            o, left = outcomes(m, j, list(m.d)), 0.0
            for name, col in OUT_COL.items():
                ax.barh(i, 100 * o[name], left=left, color=col, height=0.66, edgecolor="white", linewidth=2)
                if o[name] > 0.06 and name in ("correct side", "wrong side"):
                    ax.text(left + 50 * o[name], i, f"{100 * o[name]:.0f}%", ha="center", va="center",
                            fontsize=8.5, color="white", fontweight="bold")
                left += 100 * o[name]
        ax.set_yticks(range(len(ms)), [m.label for m in ms])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of test images with a requested direction")
        ax.set_title(names[j])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUT_COL.values()]
    fig.legend(handles, list(OUT_COL), ncol=4, loc="lower left", bbox_to_anchor=(0.01, -0.02 - 0.3 / len(models)),
               fontsize=8.5)
    fig.tight_layout()
    save(fig, out / "fig_outcomes")

    # ---- forest: paired difference vs the reference model
    ref, others = models[0], models[1:]
    measures = [("ssis_shift", "Shadow shift toward the correct side\n(SSIS, object widths)"),
                ("vlm_score", "Light score toward the requested side\n(VLM, -1 to 1)"),
                ("pickscore", "PickScore (image quality)")]
    measures = [x for x in measures if ref.has(x[0])]
    fig, axes = plt.subplots(1, len(measures), figsize=(4.4 * len(measures), 0.45 * len(others) + 1.4),
                             squeeze=False, sharey=True)
    for ax, (mid, title) in zip(axes[0], measures):
        rows = [(i, m, B.paired(ref, m, mid, subs["Overall"], a.reps)) for i, m in enumerate(others) if m.has(mid)]
        rows = [r for r in rows if r[2]]
        for (i, m, r), ph in zip(rows, B.holm([r[2]["p"] for r in rows])):
            col = PALETTE[(models.index(m)) % len(PALETTE)]
            ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=2.2, solid_capstyle="round")
            ax.plot(r["diff"], i, "o", color=col, ms=8, mec="white", mew=1.5)
            ax.annotate(f"{r['diff']:+.3f}{stars(ph)}", (r["hi"], i), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color="#333333")
        ax.axvline(0, color="#999999", lw=1)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel(f"difference from {ref.label}")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.3 * (hi - lo))
    axes[0][0].set_yticks(range(len(others)), [m.label for m in others])
    axes[0][0].invert_yaxis()
    fig.suptitle(f"Paired over {len(subs['Overall']) // 2} test prompts (seeds averaged); bars: 95% bootstrap "
                 "interval; stars: Holm-adjusted sign-flip p", x=0.01, ha="left", fontsize=9.5, color=INK_2)
    fig.tight_layout()
    save(fig, out / "fig_forest")

    # ---- subsets
    cols = ["Overall", "ID", "OOD"] + [s for s in subs if s in B.ID_BLOCKS + B.OOD_BLOCKS]
    fig, axes = plt.subplots(len(judges), 1, figsize=(11.5, 3.2 * len(judges)), squeeze=False, sharex=True)
    for ax, j in zip(axes[:, 0], judges):
        ms = [m for m in models if m.has(f"{j}_correct")]
        for i, m in enumerate(ms):
            col = PALETTE[models.index(m) % len(PALETTE)]
            xs = [c + (i - (len(ms) - 1) / 2) * 0.1 for c in range(len(cols))]
            ys = [100 * B.rate(m, f"{j}_correct", subs[s]) for s in cols]
            ax.plot(xs, ys, "o", color=col, ms=6.5, mec="white", mew=1, label=m.label)
        ax.axvspan(-0.5, 2.5, color="#f4f4f4", zorder=-1)
        ax.axvline(4.5, color="#dddddd", lw=1)
        ax.set_ylabel(f"correct side, % ({j.upper()})")
        ax.grid(axis="y", color=GRID)
        ax.set_title(names[j])
    axes[-1, 0].set_xticks(range(len(cols)), [c.replace("_", " ") for c in cols], rotation=0, fontsize=8.5)
    axes[0, 0].legend(ncol=min(4, len(models)), fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.1))
    axes[-1, 0].set_xlabel("ID blocks: id_single, id_pairs   |   OOD blocks: the six to the right   "
                           "(about ±7 points of sampling noise per block)")
    fig.tight_layout()
    save(fig, out / "fig_subsets")
    print(f"plots -> {out}")


if __name__ == "__main__":
    main()
