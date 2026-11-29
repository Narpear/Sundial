"""Score runs with the direction reward: load, per-image scores, summaries, paired statistics. Standard library only.

A run is a folder name shared by runs/ and results/:
    runs/<run>/      images/ and manifest.jsonl           (generated, not in git)
    results/<run>/   manifest.jsonl and pairs.jsonl       (written by modal_ssis.py), then scores and reports
Scoring reads only results/<run>/, so the reward can be changed and re-scored without images or a GPU.
The reward is imported from sundial/reward/direction.py: exactly the number training uses.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from sundial.labeling.agreement import wilson_ci as wilson
from sundial.reward.consistency import r_cons
from sundial.reward.direction import MIN_SCORE, NO_SHADOW, direction_reward, shadow_offset

RUNS, RESULTS = Path("runs"), Path("results")
OUTCOMES = ("correct", "no_side", "wrong", "no_shadow")
OUTCOME_NAMES = {"correct": "correct side", "no_side": "no clear side", "wrong": "wrong side",
                 "no_shadow": "no shadow found"}
BREAKDOWNS = ("phrasing", "direction", "split", "block", "setting", "category")  # a field missing from
# every manifest is left out of the report


# ------------------------------------------------------------------------------------------ stats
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
def load_run(run: str, results: Path = RESULTS) -> list[dict]:
    """The run's manifest joined with its SSIS output (original and mirrored), one row per image."""
    d = Path(results) / run
    for name in ("manifest.jsonl", "pairs.jsonl"):
        if not (d / name).exists():
            raise SystemExit(f"{d / name} not found: run `modal run sundial/verifier/modal_ssis.py --run {run}` first")
    manifest = read_jsonl(d / "manifest.jsonl")
    ssis, flipped, width = {}, {}, {}
    for r in read_jsonl(d / "pairs.jsonl"):
        (flipped if r.get("flipped") else ssis)[r["image_id"]] = r["pairs"]
        if r.get("flipped") and r.get("hw"):
            width[r["image_id"]] = r["hw"][1]
    missing = [m["image_id"] for m in manifest if m["image_id"] not in ssis]
    if missing:
        raise SystemExit(f"{run}: {len(missing)} images have no SSIS output, e.g. {missing[:3]}")
    rows = []
    for m in manifest:
        rows.append(dict(method=run, image_id=m["image_id"], prompt=m.get("prompt_original", m["prompt"]),
                         prompt_used=m["prompt"], seed=m.get("seed"), target=m.get("direction"),
                         direction=m.get("direction"), phrasing=m.get("phrasing"), split=m.get("split"),
                         block=m.get("block"), setting=m.get("setting"),
                         object=(m.get("objects") or ["?"])[0], category=(m.get("categories") or ["?"])[0],
                         pairs=ssis[m["image_id"]], pairs_flipped=flipped.get(m["image_id"]),
                         width=width.get(m["image_id"]),
                         n_objects=m.get("n_objects", len(m.get("objects") or []) or None)))
    return rows


_SIDE_SIGN = {"left": 1.0, "right": -1.0}  # light from the left -> shadow expected to the right (+x)


def outcome(res, dead_zone, target=None):
    """Sort an image for the accuracy metric. Uses the measured offset in object widths (the side of the
    shadow), not R_dir, so the metric stays the same whatever shape the reward has: a side counts when
    the shadow leans more than `dead_zone` object widths (0.1, as in the midway report)."""
    if not res["shadow_found"]:
        return "no_shadow"
    if res["r_dir"] is None or target not in _SIDE_SIGN:
        return "no_side"
    lean = _SIDE_SIGN[target] * res["offset"]
    if lean > dead_zone:
        return "correct"
    if lean < -dead_zone:
        return "wrong"
    return "no_side"


def score_rows(rows, dead_zone):
    for r in rows:
        mirror = r["pairs_flipped"] if r.get("width") is not None else None
        res = direction_reward(r["pairs"], r["target"], mirror_pairs=mirror, width=r.get("width"))
        from_mirror = res["offset"] is not None and shadow_offset(r["pairs"]) is None
        r.update(reward=res["reward"], r_dir=res["r_dir"], offset=res["offset"], from_mirror=from_mirror,
                 has_shadow=res["shadow_found"], n_pairs=res["n_pairs"], n_used=res["n_used"])
        r["r_cons"] = r_cons(r["pairs"], n_objects=r.get("n_objects"))  # logged; not yet in "reward"
        r["outcome"] = outcome(res, dead_zone, r["target"])
        r["correct"] = r["outcome"] == "correct"
        # the mirror check compares two independent passes, so it uses the original image's own offset
        r["offset_original"] = direction_reward(r["pairs"], None)["offset"]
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
    both = [r for r in rows if r["offset_original"] is not None and r.get("offset_flipped") is not None]
    flips = sum((r["offset_original"] > 0) != (r["offset_flipped"] > 0) for r in both)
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
        f"SSIS confidence >= {MIN_SCORE}, mirror retry when the image has no trusted pair. Reward = `sundial/reward/direction.py` (no shadow = {NO_SHADOW}). "
        f"A side counts when the shadow leans more than {report['dead_zone']} object widths. {M[names[0]]['overall']['n']} images "
        f"({M[names[0]]['overall']['n_directed']} ask for a side)" + (" in the reference run; paired on (prompt, seed). " if report["paired"] else ". ")
        + "Accuracy and reward are over the prompts that ask for a side.",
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
    if report["paired"]:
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


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def describe(rows: list[dict]) -> dict:
    """Everything reported about one run: overall, mirror test, and a breakdown per field that varies."""
    out = {"overall": summarize(rows), "mirror": mirror(rows)}
    for field in BREAKDOWNS:
        if len({r[field] for r in rows if r["target"] is not None} - {None, "?"}) < 2:
            continue  # missing from the manifests, or one value for every prompt: nothing to compare
        groups = defaultdict(list)
        for r in rows:
            if r["target"] is not None:  # breakdowns are of side accuracy: prompts that ask for a side
                groups[str(r[field])].append(r)
        out[f"by_{field}"] = {g: summarize(gr) for g, gr in sorted(groups.items())}
    return out


def write_scores(rows: list[dict], path: Path) -> None:
    """One line per image."""
    r4 = lambda x: None if x is None else round(x, 4)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "prompt", "seed", "target", "phrasing", "split", "object", "category", "n_pairs",
                    "n_used", "has_shadow", "offset", "offset_mirrored", "r_dir", "r_cons", "reward", "outcome"])
        for r in rows:
            w.writerow([r["image_id"], r["prompt"], r["seed"], r["target"], r["phrasing"], r["split"], r["object"],
                        r["category"], r["n_pairs"], r["n_used"], r["has_shadow"], r4(r["offset"]),
                        r4(r.get("offset_flipped")), r4(r["r_dir"]), r4(r.get("r_cons")), round(r["reward"], 4),
                        r["outcome"]])
