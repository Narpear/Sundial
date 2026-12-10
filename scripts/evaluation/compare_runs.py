"""Compare runs (e.g. untuned SD3.5-M vs LGTM) with the direction reward.

    python scripts/evaluation/compare_runs.py --runs test_sd35 test_sd35_lgtm --out results/comparisons/my_name
    python scripts/evaluation/compare_runs.py              # the stored comparison: results/comparisons/test960_sd35
    ... add --seeds 1000 to compare only the images with that seed

Reads results/<run>/manifest.jsonl and pairs.jsonl for each run; the first run is the reference. Images pair on
(prompt, seed); a manifest's "prompt_original" is used when present, so a run that removed the direction words
still pairs with the untuned image of the same prompt.

Writes to --out: report.md, summary.json, figures/ (needs matplotlib):
  per run    reward (no shadow = -1), outcome of every image (correct / no clear / wrong side / no shadow), breakdowns
  paired     reward difference with a bootstrap CI, win / tie / loss, exact McNemar test on side correctness
  mirror     does the measured offset flip sign on the mirrored image?
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.evaluation.scoring import (OUTCOME_NAMES, OUTCOMES, RESULTS, _mean, boot_mean, describe, load_run,  # noqa: E402
                                        paired, render, score_rows)
from sundial.reward.direction import MIN_SCORE, NO_SHADOW  # noqa: E402


DEFAULT_RUNS = {"test_sd35": "SD3.5-M", "test_sd35_lgtm": "SD3.5-M + LGTM"}  # run: name in the figures
DEFAULT_OUT, DEFAULT_TITLE = "test960_sd35", "the 960 test prompts"


# ------------------------------------------------------------------------------------------ figures
# Outcome colors: correct = blue, wrong = orange (categorical slots 1-2 of the reference palette, CVD-
# validated), the two outcomes with no direction in neutral grays; every segment is labelled too.
COLORS = {"correct": "#2a78d6", "no_side": "#b4b3ad", "wrong": "#eb6834", "no_shadow": "#6f6e69"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(plt):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})


def figures(report, rows_by, names, labels, out: Path, plot_pairs=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no figures")
        return []
    _style(plt)
    out.mkdir(parents=True, exist_ok=True)
    made = []

    # Fig 1: outcome of every image, per method (one whole split into parts)
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(names) + 0.9))
    for i, n in enumerate(names):
        s = report["methods"][n]["overall"]
        left = 0.0
        for o in OUTCOMES:
            w = s[f"{o}_rate"]
            if w <= 0:
                continue
            ax.barh(i, w - 0.004, left=left, height=0.6, color=COLORS[o], edgecolor="white", linewidth=1)
            if w >= 0.06:
                txt = "white" if o in ("correct", "no_shadow") else INK
                ax.text(left + 0.008, i, f"{100 * w:.0f}%", va="center", ha="left", fontsize=8, color=txt)
            left += w
    ax.set_yticks(range(len(names)), [labels[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(f"share of the {report['methods'][names[0]]['overall']['n_directed']} test prompts that ask for a side")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [matplotlib.patches.Patch(color=COLORS[o], label=OUTCOME_NAMES[o]) for o in OUTCOMES]
    ax.legend(handles=handles, ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8,
              handlelength=1, columnspacing=1.2)
    fig.savefig(out / "fig_outcomes.pdf")
    fig.savefig(out / "fig_outcomes.png")
    plt.close(fig)
    made.append("fig_outcomes")

    # Fig 2: paired reward per prompt; default: the reference vs each other method
    plot_pairs = plot_pairs or [(names[0], n) for n in names[1:]]
    ncol = min(len(plot_pairs), 3 if len(plot_pairs) != 4 else 2)
    nrow = math.ceil(len(plot_pairs) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.3 * nrow), squeeze=False)
    for ax in axes.flat[len(plot_pairs):]:
        ax.set_visible(False)
    for ax, (ref, n) in zip(axes.flat, plot_pairs):
        p = report["paired"][f"{n}_vs_{ref}"]
        rng = random.Random(0)
        for j, (ph, lab) in enumerate((("light", "names the light"), ("shadow", "names the shadow"))):
            pts = [(x, y) for x, y, q in p["points"] if q == ph]
            jx = [x + rng.uniform(-0.025, 0.025) for x, _ in pts]  # jitter: many images sit exactly at -1
            jy = [y + rng.uniform(-0.025, 0.025) for _, y in pts]
            ax.scatter(jx, jy, s=22, color=SERIES[j], edgecolor="white", linewidth=0.8, label=lab, zorder=3)
        ax.plot([-1.1, 1.1], [-1.1, 1.1], color=INK2, lw=1, ls="--", zorder=1)
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.12, 1.12)
        ax.set_aspect("equal")
        ax.set_xlabel(f"reward, {labels[ref]}")
        ax.set_ylabel(f"reward, {labels[n]}")
        # the axis labels name both sets; the title only gives the counts (long names would collide)
        ax.set_title(f"y higher: {p['win']} · lower: {p['loss']} · same: {p['tie']}", fontsize=8.5, color=INK)
    fig.tight_layout()
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.01 / nrow))
    fig.savefig(out / "fig_paired.pdf")
    fig.savefig(out / "fig_paired.png")
    plt.close(fig)
    made.append("fig_paired")

    # Fig 3: side accuracy by subgroup, with Wilson 95% intervals. One colour per method, so at most
    # three methods (the palette's colour-blind-safe limit for overlapping marks); skipped beyond that.
    if len(names) > len(SERIES):
        print(f"fig_accuracy_by_group skipped: {len(names)} methods > {len(SERIES)} colours")
        return made + _fig_offset(plt, matplotlib, rows_by, names, labels, out)
    return made + _fig_accuracy(plt, matplotlib, report, names, labels, out) + _fig_offset(plt, matplotlib, rows_by, names, labels, out)


def _fig_accuracy(plt, matplotlib, report, names, labels, out):
    groups = [("all prompts", None, None), ("names the light", "phrasing", "light"),
              ("names the shadow", "phrasing", "shadow"), ("light from left", "direction", "left"),
              ("light from right", "direction", "right")]
    M0 = report["methods"][names[0]]
    groups += [(b.replace("_", " "), "block", b) for b in M0.get("by_block", {})]
    groups = [g for g in groups if g[1] is None or g[2] in M0.get(f"by_{g[1]}", {})]  # drop groups with no data
    fig, ax = plt.subplots(figsize=(6.5, 1.0 + 0.32 * len(groups)))
    k = len(names)
    for j, n in enumerate(names):
        for i, (lab, field, val) in enumerate(groups):
            s = (report["methods"][n]["overall"] if field is None
                 else report["methods"][n].get(f"by_{field}", {}).get(val))
            if s is None:
                continue
            y = i + (j - (k - 1) / 2) * 0.22
            lo, hi = s["correct_ci"]
            ax.plot([lo, hi], [y, y], color=SERIES[j], lw=2, solid_capstyle="round")
            ax.scatter([s["correct_rate"]], [y], s=30, color=SERIES[j], edgecolor="white", linewidth=1, zorder=3,
                       label=labels[n] if i == 0 else None)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.invert_yaxis()
    ax.set_ylim(len(groups) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("images whose shadow shows the requested side (95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out / "fig_accuracy_by_group.pdf")
    fig.savefig(out / "fig_accuracy_by_group.png")
    plt.close(fig)
    return ["fig_accuracy_by_group"]


def _fig_offset(plt, matplotlib, rows_by, names, labels, out):
    # Fig 4: where the shadows go, split by the side the prompt asked for. A method that follows the
    # prompt pushes "light from left" prompts to the right (+) and "light from right" prompts to the left (-).
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(names) + 1.1))
    for j, (side, lab) in enumerate((("left", "prompt asks for light from the left"),
                                      ("right", "prompt asks for light from the right"))):
        for i, n in enumerate(names):
            offs = [max(-1.0, min(1.0, r["offset"])) for r in rows_by[n] if r["target"] == side and r["offset"] is not None]
            m = _mean(offs)
            lo, hi = boot_mean(offs)
            y = i + (j - 0.5) * 0.24
            ax.plot([lo, hi], [y, y], color=SERIES[j], lw=2, solid_capstyle="round")
            ax.scatter([m], [y], s=30, color=SERIES[j], edgecolor="white", linewidth=1, zorder=3,
                       label=lab if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(names)), [labels[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel("mean shadow offset, object widths, clipped to ±1 (95% CI)\n"
                  "← shadow to the left (light from right)      shadow to the right (light from left) →")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.savefig(out / "fig_offset_by_side.pdf")
    fig.savefig(out / "fig_offset_by_side.png")
    plt.close(fig)
    return ["fig_offset_by_side"]


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=None, help="run names (first = reference); default: the stored comparison")
    ap.add_argument("--seeds", nargs="*", type=int, default=[], help="keep only these seeds in every run (default: all)")
    ap.add_argument("--labels", nargs="*", default=[], help="run=Display name, for the figures")
    ap.add_argument("--plot-pairs", nargs="*", default=[],
                    help="b:a = scatter b against a in fig_paired (a listed before b in --runs); "
                         "default: the reference against each other run")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=None, help="required when you pass --runs or --seeds")
    ap.add_argument("--title", default=None, help="what the runs are, for the report heading")
    ap.add_argument("--dead-zone", type=float, default=0.1,
                    help="|R_dir| must exceed this to count as a side (reporting only, not the reward)")
    args = ap.parse_args()
    if args.out is None:
        if args.runs or args.seeds:
            ap.error("--out is required with --runs or --seeds")
        args.out = args.results / "comparisons" / DEFAULT_OUT
        args.title = args.title or DEFAULT_TITLE
    names = args.runs or list(DEFAULT_RUNS)
    rows_by = {n: [r for r in score_rows(load_run(n, args.results), args.dead_zone)
                   if not args.seeds or r["seed"] in args.seeds] for n in names}
    for n in names:
        if not rows_by[n]:
            raise SystemExit(f"{n} has no images with seed {args.seeds}")
    labels = {n: DEFAULT_RUNS.get(n, n) for n in names} | dict(s.split("=", 1) for s in args.labels)
    args.out.mkdir(parents=True, exist_ok=True)

    report = {"title": args.title or args.out.name, "dead_zone": args.dead_zone, "min_score": MIN_SCORE,
              **({"seeds": args.seeds} if args.seeds else {}),
              "reference": names[0], "methods": {n: describe(rows_by[n]) for n in names}, "paired": {}}
    print(f"SSIS conf >= {MIN_SCORE} (+ mirror retry); side counted when the shadow leans > {args.dead_zone} object widths; no shadow -> reward {NO_SHADOW}\n")
    for n in names:
        s = report["methods"][n]["overall"]
        print(f"{n:15s} reward {s['mean_reward']:+.3f} [{s['mean_reward_ci'][0]:+.3f}, {s['mean_reward_ci'][1]:+.3f}]  "
              + "  ".join(f"{OUTCOME_NAMES[o]} {s[f'{o}_rate']:.0%}" for o in OUTCOMES))
    print()
    for a, b in itertools.combinations(names, 2):
        p = paired(rows_by[a], rows_by[b])
        if p is None:
            continue
        report["paired"][f"{b}_vs_{a}"] = p
        print(f"{b} vs {a} (n={p['n_pairs']}): reward diff {p['mean_diff']:+.3f} "
              f"[{p['mean_diff_ci'][0]:+.3f}, {p['mean_diff_ci'][1]:+.3f}]  W/T/L {p['win']}/{p['tie']}/{p['loss']}  "
              f"McNemar p={p['mcnemar_p']:.3g}  outcome changed {p['outcome_changed']:.0%}")

    plot_pairs = []
    for spec in args.plot_pairs:
        b, a = spec.split(":")
        if f"{b}_vs_{a}" not in report["paired"]:
            raise SystemExit(f"--plot-pairs {spec}: list {a} before {b} in --runs")
        plot_pairs.append((a, b))
    plot_pairs = plot_pairs or [(names[0], n) for n in names[1:] if f"{n}_vs_{names[0]}" in report["paired"]]
    figs = figures(report, rows_by, names, labels, args.out / "figures", plot_pairs) if plot_pairs else []
    slim = json.loads(json.dumps(report))
    for p in slim["paired"].values():
        p.pop("points", None)
    (args.out / "summary.json").write_text(json.dumps(slim, indent=1))
    (args.out / "report.md").write_text(render(report, names))
    print(f"\nwrote {args.out}/report.md, summary.json" + (f", figures/{{{','.join(figs)}}}.pdf/.png" if figs else ""))


if __name__ == "__main__":
    main()
