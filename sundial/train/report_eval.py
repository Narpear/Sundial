"""The 27 Nov experiments report's analysis, applied to runs/sft_v2/eval_report/ (made by modal_sft_v2.py
--step eval_report). Standard library only.

Definitions (report section 1):
    offset      sundial.reward measured_offset: area-weighted (shadow x - object x) / object width over SSIS pairs
                with confidence >= 0.3; the mirrored image's pairs when the image has none. + = shadow to the right.
    correct / wrong side   |offset| >= CLEAR (0.3 object widths, sundial.train.sft_data) on the side the prompt
                implies / the other side. "Light from the left" -> shadow on the right.
    no clear side          a shadow, |offset| < 0.3.        no shadow   no trusted pair in the image or its mirror.
    gap         mean offset (clipped to [-1, 1], images with a shadow) of 'light from the left' prompts minus
                'light from the right' prompts. 0 = the word makes no difference.
    shift       per prompt: s * clip(offset) for the model minus the same for the untrained model, same prompt and
                seed (no shadow counts as 0); mean, bootstrap 95% interval, sign-flip permutation p (two-sided).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from sundial.evaluation.scoring import mcnemar_exact
from sundial.reward.direction import measured_offset, trusted, unmirror
from sundial.train.sft_data import CLEAR

_SIGN = {"left": 1.0, "right": -1.0}


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def _read(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def image_facts(r: dict) -> dict:
    """offset, the pairs it came from, and the side category for one result row."""
    width = r["hw"][1]
    off = measured_offset(r["pairs"], r["mirror_pairs"], width)
    used = trusted(r["pairs"])
    if not used and r["mirror_pairs"]:
        used = trusted([unmirror(q, width) for q in r["mirror_pairs"]])
    d = r.get("direction")
    if off is None:
        cat = "no_shadow"
    elif abs(off) < CLEAR:
        cat = "no_clear_side"
    elif d in _SIGN:
        cat = "correct" if _SIGN[d] * off > 0 else "wrong"
    else:
        cat = "leans_right" if off > 0 else "leans_left"
    return {"offset": off, "used": used, "category": cat}


def _boot(xs: list[float], iters: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng, n = random.Random(seed), len(xs)
    ms = sorted(sum(rng.choice(xs) for _ in range(n)) / n for _ in range(iters))
    return ms[int(0.025 * iters)], ms[int(0.975 * iters) - 1]


def _perm_p(xs: list[float], iters: int = 10000, seed: int = 0) -> float:
    rng, n = random.Random(seed), len(xs)
    obs = abs(sum(xs) / n)
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in xs) / n) >= obs - 1e-12 for _ in range(iters))
    return (hits + 1) / (iters + 1)


def directed_metrics(rows: list[dict]) -> dict:
    facts = [image_facts(r) for r in rows]
    n = len(rows)
    cnt = {c: sum(f["category"] == c for f in facts) for c in ("correct", "wrong", "no_clear_side", "no_shadow")}
    side = cnt["correct"] + cnt["wrong"]
    by_dir = {d: [_clip(f["offset"]) for r, f in zip(rows, facts) if r["direction"] == d and f["offset"] is not None]
              for d in _SIGN}
    gap = (sum(by_dir["left"]) / len(by_dir["left"]) - sum(by_dir["right"]) / len(by_dir["right"])
           if by_dir["left"] and by_dir["right"] else float("nan"))
    phr = {}
    for p in sorted({r.get("phrasing") for r in rows}):
        idx = [i for i, r in enumerate(rows) if r.get("phrasing") == p]
        phr[p] = {"n": len(idx), "pct_correct": 100 * sum(facts[i]["category"] == "correct" for i in idx) / len(idx),
                  "pct_wrong": 100 * sum(facts[i]["category"] == "wrong" for i in idx) / len(idx)}
    two = [f for r, f in zip(rows, facts) if r.get("n_objects") == 2]
    both = [f for f in two if len(f["used"]) >= 2]
    from sundial.reward.pairs import pair_offset
    same = [f for f in both if len({pair_offset(p) > 0 for p in f["used"]}) == 1]
    return {"n": n, "pct_correct_side": 100 * cnt["correct"] / n, "pct_wrong_side": 100 * cnt["wrong"] / n,
            "pct_no_clear_side": 100 * cnt["no_clear_side"] / n, "pct_no_shadow": 100 * cnt["no_shadow"] / n,
            "pct_clearly_sideways": 100 * side / n,
            "correct_among_sideways_pct": 100 * cnt["correct"] / side if side else None,
            "gap": gap, "by_phrasing": phr, **{f"n_{k}": v for k, v in cnt.items()},
            "two_objects": {"n": len(two), "both_shadows_found": len(both),
                            "pct_same_way": 100 * len(same) / len(both) if both else None},
            "pickscore_mean": sum(r["pickscore"] for r in rows) / n, "_facts": facts}


def nodir_metrics(rows: list[dict]) -> dict:
    facts = [image_facts(r) for r in rows]
    cnt = {c: sum(f["category"] == c for f in facts) for c in ("no_clear_side", "leans_left", "leans_right", "no_shadow")}
    return {"n": len(rows), "shadow_found": len(rows) - cnt["no_shadow"], **{f"n_{k}": v for k, v in cnt.items()},
            "pickscore_mean": sum(r["pickscore"] for r in rows) / len(rows)}


def paired(base: list[dict], model: list[dict], bf: list[dict], mf: list[dict]) -> dict:
    """Same prompt and seed: shift toward the correct side, fixed/broke counts, McNemar, PickScore change."""
    assert [r["id"] for r in base] == [r["id"] for r in model]
    tow = lambda r, f: 0.0 if f["offset"] is None else _SIGN[r["direction"]] * _clip(f["offset"])
    diffs = [tow(m, g) - tow(b, a) for b, a, m, g in zip(base, bf, model, mf)]
    fixed = sum(a["category"] != "correct" and g["category"] == "correct" for a, g in zip(bf, mf))
    broke = sum(a["category"] == "correct" and g["category"] != "correct" for a, g in zip(bf, mf))
    pdiff = [m["pickscore"] - b["pickscore"] for b, m in zip(base, model)]
    return {"shift_mean": sum(diffs) / len(diffs), "shift_ci95": list(_boot(diffs)), "shift_p": _perm_p(diffs),
            "fixed": fixed, "broke": broke, "mcnemar_p_correct": mcnemar_exact(broke, fixed),
            "pickscore_diff_mean": sum(pdiff) / len(pdiff), "pickscore_diff_ci95": list(_boot(pdiff))}


def write_report(root: Path, models: list[str]) -> Path:
    root = Path(root)
    res = {m: {k: _read(root / m / k / "results.jsonl") for k in ("dir", "nodir")} for m in models}
    d = {m: directed_metrics(res[m]["dir"]) for m in models}
    nd = {m: nodir_metrics(res[m]["nodir"]) for m in models}
    base = models[0]
    pr = {m: paired(res[base]["dir"], res[m]["dir"], d[base]["_facts"], d[m]["_facts"]) for m in models[1:]}
    allps = {m: sum(r["pickscore"] for k in ("dir", "nodir") for r in res[m][k]) / 240 for m in models}
    trained = models[1:]
    best = max(trained, key=lambda m: (d[m]["pct_correct_side"], -d[m]["pct_wrong_side"]))
    cost = [json.loads(l) for l in (root / "log.jsonl").read_text().splitlines() if l.strip()] \
        if (root / "log.jsonl").exists() else []

    f1 = lambda x: "n/a" if x is None or x != x else f"{x:.0f}%"
    L = ["# SFT v2: evaluation as in the 27 Nov experiments report", "",
         "Validation prompts only (192 with a direction, 48 without); full prompts with the direction words, no LGTM; "
         "seed 1000 + i (with a direction) / 2000 + i (without), as `modal_sft.py` val() / val_nodir(); Flow-GRPO "
         f"evaluation sampler (40 steps, guidance 4.5, 512 px). Clear side = at least {CLEAR} object widths. "
         "Same prompt and seed for every model.", "",
         "## Main result (192 prompts with a direction)", "",
         "| | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    rows = [("Shadow on the correct side", lambda m: f1(d[m]["pct_correct_side"]) + f" ({d[m]['n_correct']})"),
            ("Shadow on the wrong side", lambda m: f1(d[m]["pct_wrong_side"]) + f" ({d[m]['n_wrong']})"),
            ("No clear side", lambda m: f1(d[m]["pct_no_clear_side"])),
            ("No shadow", lambda m: f1(d[m]["pct_no_shadow"])),
            ("Correct, among sideways shadows", lambda m: f1(d[m]["correct_among_sideways_pct"])),
            ("Shadow clearly sideways", lambda m: f1(d[m]["pct_clearly_sideways"])),
            ("Gap (object widths)", lambda m: f"{d[m]['gap']:+.2f}"),
            ("Shift toward correct side vs untrained [95% CI]",
             lambda m: "-" if m == base else f"{pr[m]['shift_mean']:+.3f} [{pr[m]['shift_ci95'][0]:+.3f}, "
                                             f"{pr[m]['shift_ci95'][1]:+.3f}]"),
            ("Better than untrained? (p)",
             lambda m: "-" if m == base else ("yes" if pr[m]["shift_ci95"][0] > 0 else "no")
             + f" ({pr[m]['shift_p']:.4f})"),
            ("Fixed / broke vs untrained (McNemar p)",
             lambda m: "-" if m == base else f"{pr[m]['fixed']} / {pr[m]['broke']} ({pr[m]['mcnemar_p_correct']:.3f})"),
            ("PickScore mean, all 240", lambda m: f"{allps[m]:.2f}"),
            ("PickScore change vs untrained, 192 [95% CI]",
             lambda m: "-" if m == base else f"{pr[m]['pickscore_diff_mean']:+.3f} "
                                             f"[{pr[m]['pickscore_diff_ci95'][0]:+.3f}, {pr[m]['pickscore_diff_ci95'][1]:+.3f}]")]
    for label, fn in rows:
        L.append(f"| {label} | " + " | ".join(fn(m) for m in models) + " |")
    L += ["", "## By wording (correct % / wrong %)", "", "| wording | " + " | ".join(models) + " |",
          "|---" * (len(models) + 1) + "|"]
    for p in d[base]["by_phrasing"]:
        L.append(f"| {p} ({d[base]['by_phrasing'][p]['n']}) | " + " | ".join(
            f"{d[m]['by_phrasing'][p]['pct_correct']:.0f} / {d[m]['by_phrasing'][p]['pct_wrong']:.0f}" for m in models) + " |")
    L += ["", "## No direction (48) and two objects", "", "| | " + " | ".join(models) + " |",
          "|---" * (len(models) + 1) + "|",
          "| No direction: shadow found (of 48) | " + " | ".join(str(nd[m]["shadow_found"]) for m in models) + " |",
          "| - sideways, left / right | " + " | ".join(f"{nd[m]['n_leans_left']} / {nd[m]['n_leans_right']}"
                                                     for m in models) + " |",
          "| Two objects: both shadows found | " + " | ".join(
              f"{d[m]['two_objects']['both_shadows_found']} of {d[m]['two_objects']['n']}" for m in models) + " |",
          "| - both pointing the same way | " + " | ".join(f1(d[m]["two_objects"]["pct_same_way"]) for m in models) + " |",
          "", f"Best checkpoint by correct-side % (tie-break: fewer wrong-side): **{best}**.", ""]
    if cost:
        tot = sum(c["seconds"] for c in cost)
        L += [f"Evaluation GPU time {tot / 60:.0f} min, about ${sum(c['gpu_cost_usd_estimate'] for c in cost):.2f} "
              "(A100-80GB list rate, GPU only; SSIS calls excluded).", ""]
    (root / "report.md").write_text("\n".join(L))
    strip = lambda x: {k: v for k, v in x.items() if not k.startswith("_")}
    (root / "summary.json").write_text(json.dumps({"best_checkpoint": best, "directed": {m: strip(d[m]) for m in models},
                                                   "nodir": nd, "paired_vs_untrained": pr,
                                                   "pickscore_mean_all": allps}, indent=1) + "\n")
    return root / "report.md"
