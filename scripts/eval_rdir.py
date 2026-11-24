"""Compare image sets (e.g. base SD3.5-M vs LGTM on SD3.5-M) with SSIS + the direction reward.

The reward is imported from sundial/reward/direction.py, so this is exactly the number training uses
(gate + R_dir; no copy that can drift).

INPUT
  --methods name=DIR ...   each DIR holds manifest.jsonl (one line per image: image_id, prompt, seed,
                           direction, phrasing, split, objects, categories) and images/
  --pairs DIR              DIR/<name>.jsonl = SSIS output for that set (sundial/verifier/modal_app.py
                           --step folder), one line per image and per mirrored image
  The first method is the reference that every other one is paired against.
  Pairing is on (prompt, seed); a manifest's "prompt_original" is used when present (e.g. a run that
  removed the direction words from the prompt still pairs with the base image of the same prompt).

WHAT IT REPORTS (printed + written to --out)
  per method   reward (the training number: no shadow = -1), R_dir on images where SSIS found a shadow,
               the outcome of every image: correct side / no clear side / wrong side / no shadow
               (side counted when |R_dir| > --dead-zone), side accuracy with a Wilson 95% interval
  breakdowns   by phrasing (light / shadow), by requested side, by split, by object category
  paired       every pair of methods on the same (prompt, seed): mean reward difference with a paired
               bootstrap CI, win / tie / loss, exact McNemar test on side correctness, and the share
               of prompts whose outcome changes
  mirror test  per method: does the measured offset flip sign on the mirrored image?
  files        summary.json, per_image.csv, report.md, figures/*.pdf + *.png (needs matplotlib)

    python scripts/eval_rdir.py --methods lgtm_base=runs/eval_images/test96/lgtm_base \\
        lgtm=runs/eval_images/test96/lgtm base=runs/eval_images/test96/base \\
        --pairs data/eval/test96/pairs --out data/eval/test96
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.reward.direction import MIN_SCORE, NO_SHADOW, direction_reward  # noqa: E402

OUTCOMES = ("correct", "no_side", "wrong", "no_shadow")
OUTCOME_NAMES = {"correct": "correct side", "no_side": "no clear side", "wrong": "wrong side",
                 "no_shadow": "no shadow found"}
BREAKDOWNS = ("phrasing", "direction", "split", "block", "setting", "category")  # a field missing from every
# manifest (e.g. "block" in the v1 prompts, "categories" in v2) is left out of the report


# ------------------------------------------------------------------------------------------ stats
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_mean(xs, iters=10000, seed=0):
    rng = random.Random(seed)
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    ms = sorted(sum(rng.choice(xs) for _ in range(n)) / n for _ in range(iters))
    return ms[int(0.025 * iters)], ms[int(0.975 * iters) - 1]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


# ------------------------------------------------------------------------------------------ data
def load_method(name, img_dir: Path, pairs_dir: Path):
    manifest = [json.loads(l) for l in (img_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    ssis, flipped = {}, {}
    for line in (pairs_dir / f"{name}.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            (flipped if r.get("flipped") else ssis)[r["image_id"]] = r["pairs"]
    missing = [m["image_id"] for m in manifest if m["image_id"] not in ssis]
    if missing:
        raise SystemExit(f"{name}: {len(missing)} images have no SSIS output, e.g. {missing[:3]}")
    rows = []
    for m in manifest:
        rows.append(dict(method=name, image_id=m["image_id"], prompt=m.get("prompt_original", m["prompt"]), prompt_used=m["prompt"], seed=m.get("seed"),
                         target=m.get("direction"), direction=m.get("direction"), phrasing=m.get("phrasing"), split=m.get("split"),
                         block=m.get("block"), setting=m.get("setting"),
                         object=(m.get("objects") or ["?"])[0], category=(m.get("categories") or ["?"])[0],
                         pairs=ssis[m["image_id"]], pairs_flipped=flipped.get(m["image_id"])))
    return rows


def outcome(res, dead_zone):
    if not res["shadow_found"]:
        return "no_shadow"
    if res["r_dir"] is None:
        return "no_side"
    if res["r_dir"] > dead_zone:
        return "correct"
    if res["r_dir"] < -dead_zone:
        return "wrong"
    return "no_side"


def score_rows(rows, dead_zone):
    for r in rows:
        res = direction_reward(r["pairs"], r["target"])
        r.update(reward=res["reward"], r_dir=res["r_dir"], offset=res["offset"],
                 has_shadow=res["shadow_found"], n_pairs=res["n_pairs"], n_used=res["n_used"])
        r["outcome"] = outcome(res, dead_zone)
        r["correct"] = r["outcome"] == "correct"
        if r["pairs_flipped"] is not None:
            r["offset_flipped"] = direction_reward(r["pairs_flipped"], None)["offset"]
    return rows


def summarize(rows):
    d = [r for r in rows if r["target"] is not None]
    nd = [r for r in rows if r["target"] is None]
    n = len(d)
    out = {"n": len(rows), "n_directed": n, "n_no_direction": len(nd)}
    # prompts without a side: nothing to compare, only "is there a shadow at all" (reward 0 vs -1)
    k = sum(r["has_shadow"] for r in nd)
    out["no_direction_shadow_rate"] = k / len(nd) if nd else float("nan")
    out["no_direction_shadow_ci"] = list(wilson(k, len(nd)))
    out["mean_reward"] = _mean(r["reward"] for r in d)
    out["mean_reward_ci"] = list(boot_mean([r["reward"] for r in d]))
    rd = [r["r_dir"] for r in d if r["r_dir"] is not None]
    out["n_shadow"] = len(rd)
    out["mean_r_dir_given_shadow"] = _mean(rd)
    out["mean_r_dir_given_shadow_ci"] = list(boot_mean(rd))
    for o in OUTCOMES:
        k = sum(r["outcome"] == o for r in d)
        out[o] = k
        out[f"{o}_rate"] = k / n if n else float("nan")
        out[f"{o}_ci"] = list(wilson(k, n))
    out["side_acc"] = out["correct_rate"]
    called = out["correct"] + out["wrong"]
    out["acc_when_side_called"] = out["correct"] / called if called else float("nan")
    out["acc_when_side_called_ci"] = list(wilson(out["correct"], called))
    return out


def paired(a_rows, b_rows, iters=10000, seed=0):
    key = lambda r: (r["prompt"], r["seed"])
    a = {key(r): r for r in a_rows if r["target"] is not None}
    b = {key(r): r for r in b_rows if r["target"] is not None}
    common = sorted(set(a) & set(b), key=str)
    if not common:
        return None
    diffs = [b[k]["reward"] - a[k]["reward"] for k in common]
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(iters))
    only_b = sum(b[k]["correct"] and not a[k]["correct"] for k in common)
    only_a = sum(a[k]["correct"] and not b[k]["correct"] for k in common)
    trans = defaultdict(int)
    for k in common:
        trans[f"{a[k]['outcome']}->{b[k]['outcome']}"] += 1
    return {
        "n_pairs": n, "mean_diff": sum(diffs) / n,
        "mean_diff_ci": [ms[int(0.025 * iters)], ms[int(0.975 * iters) - 1]],
        "win": sum(d > 1e-9 for d in diffs), "tie": sum(abs(d) <= 1e-9 for d in diffs),
        "loss": sum(d < -1e-9 for d in diffs),
        "side_only_second_correct": only_b, "side_only_first_correct": only_a,
        "mcnemar_p": mcnemar_exact(only_a, only_b),
        "outcome_changed": sum(a[k]["outcome"] != b[k]["outcome"] for k in common) / n,
        "transitions": dict(sorted(trans.items())),
        "points": [(a[k]["reward"], b[k]["reward"], a[k]["phrasing"]) for k in common],
    }


def mirror(rows):
    both = [r for r in rows if r["offset"] is not None and r.get("offset_flipped") is not None]
    flips = sum((r["offset"] > 0) != (r["offset_flipped"] > 0) for r in both)
    return {"n": len(both), "sign_flips": flips, "rate": flips / len(both) if both else float("nan")}


# ------------------------------------------------------------------------------------------ report
def pct(x):
    return "n/a" if x != x else f"{100 * x:.0f}%"


def ci_s(c):
    return "n/a" if c[0] != c[0] else f"{100 * c[0]:.0f}-{100 * c[1]:.0f}%"


def render(report, names):
    M = report["methods"]
    lines = [
        f"# Direction reward on {report.get('title', 'the test sets')}",
        "",
        f"SSIS confidence >= {MIN_SCORE}. Reward = `sundial/reward/direction.py` (no shadow = {NO_SHADOW}). "
        f"A side counts when |R_dir| > {report['dead_zone']}. {M[names[0]]['overall']['n']} prompts "
        f"({M[names[0]]['overall']['n_directed']} ask for a side), one seed each; paired on (prompt, seed). "
        "Accuracy and reward are over the prompts that ask for a side.",
        "",
        "## 1. Each method",
        "",
        "| Method | Mean reward (95% CI) | Correct side | No clear side | Wrong side | No shadow | "
        "Correct when a side is read | R_dir when a shadow is found | Mirror flips |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n in names:
        s = M[n]["overall"]
        lines.append(
            f"| {n} | {s['mean_reward']:+.2f} ({s['mean_reward_ci'][0]:+.2f}, {s['mean_reward_ci'][1]:+.2f}) "
            f"| {pct(s['correct_rate'])} ({ci_s(s['correct_ci'])}) | {pct(s['no_side_rate'])} | {pct(s['wrong_rate'])} "
            f"| {pct(s['no_shadow_rate'])} | {pct(s['acc_when_side_called'])} ({s['correct']}/{s['correct'] + s['wrong']}) "
            f"| {s['mean_r_dir_given_shadow']:+.2f} (n={s['n_shadow']}) | {pct(M[n]['mirror']['rate'])} |")
    if any(M[n]["overall"]["n_no_direction"] for n in names):
        lines += ["", "Prompts that ask for no side (reward 0 if a shadow is found, -1 if not): shadow found in "
                  + ", ".join(f"{n} {pct(M[n]['overall']['no_direction_shadow_rate'])} "
                              f"(of {M[n]['overall']['n_no_direction']})" for n in names) + "."]
    lines += ["", "## 2. Paired comparisons (same prompt and seed)", "",
              "| Comparison | Mean reward difference (95% CI) | Win / tie / loss | Correct only in 2nd / only in 1st | "
              "McNemar p | Outcome changed |",
              "| --- | --- | --- | --- | --- | --- |"]
    for k, p in report["paired"].items():
        lines.append(f"| {k} | {p['mean_diff']:+.2f} ({p['mean_diff_ci'][0]:+.2f}, {p['mean_diff_ci'][1]:+.2f}) "
                     f"| {p['win']} / {p['tie']} / {p['loss']} | {p['side_only_second_correct']} / "
                     f"{p['side_only_first_correct']} | {p['mcnemar_p']:.3g} | {pct(p['outcome_changed'])} |")
    for field in BREAKDOWNS:
        if f"by_{field}" not in M[names[0]]:
            continue
        groups = sorted({g for n in names for g in M[n][f"by_{field}"]})
        lines += ["", f"## Side accuracy by {field}", "",
                  "| " + field + " | n | " + " | ".join(names) + " |",
                  "| --- | --- |" + " --- |" * len(names)]
        for g in groups:
            cells = []
            for n in names:
                s = M[n][f"by_{field}"].get(g)
                cells.append("-" if s is None else f"{pct(s['correct_rate'])} (reward {s['mean_reward']:+.2f})")
            nn = M[names[0]][f"by_{field}"].get(g, {}).get("n_directed", "?")
            lines.append(f"| {g} | {nn} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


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
    if "by_block" in M0:                    # v2 prompts: one row per test block that asks for a side
        groups += [(b.replace("_", " "), "block", b) for b in M0["by_block"]]
    else:                                   # v1 prompts (test96)
        groups += [("new objects", "split", "test_new_objects"), ("new scenes", "split", "test_new_scenes"),
                   ("new wording", "split", "test_new_wording")]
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
    ap.add_argument("--methods", nargs="+", required=True, help="name=DIR (first = reference)")
    ap.add_argument("--labels", nargs="*", default=[], help="name=Display name, for the figures")
    ap.add_argument("--plot-pairs", nargs="*", default=[],
                    help="b:a = scatter b against a in fig_paired (a listed before b in --methods); "
                         "default: the reference against each other method")
    ap.add_argument("--pairs", required=True, type=Path, help="folder with <name>.jsonl SSIS outputs")
    ap.add_argument("--out", default="results_eval", type=Path)
    ap.add_argument("--title", default=None, help="what the sets are, for the report heading")
    ap.add_argument("--dead-zone", type=float, default=0.1,
                    help="|R_dir| must exceed this to count as a side (reporting only, not the reward)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    names, rows_by = [], {}
    for spec in args.methods:
        name, path = spec.split("=", 1)
        names.append(name)
        rows_by[name] = score_rows(load_method(name, Path(path), args.pairs), args.dead_zone)
    labels = {n: n for n in names} | dict(s.split("=", 1) for s in args.labels)

    report = {"title": args.title or args.out.name, "dead_zone": args.dead_zone, "min_score": MIN_SCORE, "reference": names[0], "methods": {},
              "paired": {}}
    print(f"SSIS conf >= {MIN_SCORE}; side counted when |R_dir| > {args.dead_zone}; no shadow -> reward {NO_SHADOW}\n")
    for n in names:
        rows = rows_by[n]
        s = summarize(rows)
        report["methods"][n] = {"overall": s, "mirror": mirror(rows)}
        print(f"{n:10s} reward {s['mean_reward']:+.3f} [{s['mean_reward_ci'][0]:+.3f}, {s['mean_reward_ci'][1]:+.3f}]  "
              + "  ".join(f"{OUTCOME_NAMES[o]} {s[f'{o}_rate']:.0%}" for o in OUTCOMES))
        for field in BREAKDOWNS:
            if len({r[field] for r in rows if r["target"] is not None} - {None, "?"}) < 2:
                continue  # missing from the manifests, or one value for every prompt: nothing to compare
            groups = defaultdict(list)
            for r in rows:
                if r["target"] is not None:      # breakdowns are of side accuracy: prompts that ask for a side
                    groups[str(r[field])].append(r)
            report["methods"][n][f"by_{field}"] = {g: summarize(gr) for g, gr in sorted(groups.items())}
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
            raise SystemExit(f"--plot-pairs {spec}: list {a} before {b} in --methods")
        plot_pairs.append((a, b))
    figs = figures(report, rows_by, names, labels, args.out / "figures", plot_pairs)
    slim = json.loads(json.dumps(report))
    for p in slim["paired"].values():
        p.pop("points", None)
    (args.out / "summary.json").write_text(json.dumps(slim, indent=1))
    (args.out / "report.md").write_text(render(report, names))
    with open(args.out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "image_id", "prompt", "seed", "target", "phrasing", "split", "object", "category",
                    "n_pairs", "n_used", "has_shadow", "offset", "offset_mirrored", "r_dir", "reward", "outcome"])
        for n in names:
            for r in rows_by[n]:
                w.writerow([n, r["image_id"], r["prompt"], r["seed"], r["target"], r["phrasing"], r["split"],
                            r["object"], r["category"], r["n_pairs"], r["n_used"], r["has_shadow"],
                            None if r["offset"] is None else round(r["offset"], 4),
                            None if r.get("offset_flipped") is None else round(r["offset_flipped"], 4),
                            None if r["r_dir"] is None else round(r["r_dir"], 4), round(r["reward"], 4),
                            r["outcome"]])
    print(f"\nwrote {args.out}/report.md, summary.json, per_image.csv"
          + (f", figures/{{{','.join(figs)}}}.pdf/.png" if figs else ""))


if __name__ == "__main__":
    main()
