"""Score the baseline images with the lighting reward. Pure Python, runs on any laptop.

    python scripts/score_baselines.py --set heldout_v1

Needs runs/baselines/<set>/manifest.jsonl (from sundial/baselines/modal_generate.py) and
data/verifier/<set>/pairs.jsonl (from `modal run sundial/verifier/modal_app.py --step detect --set <set>`).

Two scores per image, both from the same SSIS pairs:
  NEW (main numbers): Adithya's continuous reward, sundial/reward/direction.py.
      reward = R_dir in [-1, 1] (shadow offset toward the expected side, in object widths, clipped),
               or -1 if SSIS finds no pair it trusts (the gate).
      Reported: mean reward (95% CI), share of images with reward > 0 (shadow on the requested side),
      share with no trusted shadow.
  OLD (for comparison): the left/right/other rule (sundial/verifier/rule.py) with the thresholds tuned
      on base200; correct = the rule's side equals the requested side ("other" counts as wrong).

Methods:
  base (1 sample)      seed 0 of each prompt as written
  base (all seeds)     all 4 seeds: the same baseline with a tighter interval
  prompt_eng           all 4 seeds of the engineered prompts
  best-of-4            per prompt, the "base" seed with the highest NEW reward (ties: lowest seed)
CAVEAT: best-of-4 is picked by the same reward that scores it, so its numbers are optimistic.
Writes runs/baselines/<set>/results.md, results.json and scored.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.labeling.agreement import wilson_ci  # noqa: E402
from sundial.reward.direction import direction_reward  # noqa: E402
from sundial.verifier.rule import Params, classify  # noqa: E402


def score_image(row, rec, params):
    new = direction_reward(rec["pairs"], row["direction"])
    old = classify(rec, params)
    return dict(row, reward=new["reward"], shadow_found=new["shadow_found"], offset=new["offset"],
                old_label=old["label"], old_correct=old["label"] == row["direction"])


def mean_ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, (float("nan"), float("nan"))
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    half = 1.96 * sd / math.sqrt(n)
    return m, (m - half, m + half)


def summarize(name, rows):
    n = len(rows)
    m, (lo, hi) = mean_ci([r["reward"] for r in rows])
    pos = sum(r["reward"] > 0 for r in rows)
    pos_lo, pos_hi = wilson_ci(pos, n)
    none = sum(not r["shadow_found"] for r in rows)
    old = sum(r["old_correct"] for r in rows)
    by_split = {}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["split"]].append(r)
    for split, rs in sorted(groups.items()):
        by_split[split] = dict(n=len(rs), mean_reward=sum(r["reward"] for r in rs) / len(rs))
    return dict(method=name, n=n, mean_reward=m, mean_reward_ci=[lo, hi],
                positive=pos / n, positive_ci=[pos_lo, pos_hi], no_shadow=none / n,
                old_rule_correct=old / n, by_split=by_split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="heldout_v1")
    args = ap.parse_args()
    run = Path("runs/baselines") / args.set
    manifest = [json.loads(l) for l in (run / "manifest.jsonl").read_text().splitlines() if l.strip()]
    pairs = {}
    for l in (Path("data/verifier") / args.set / "pairs.jsonl").read_text().splitlines():
        rec = json.loads(l)
        if not rec["flipped"]:
            pairs[rec["image_id"]] = rec
    params = Params(**json.loads(Path("data/verifier/base200/report.json").read_text())["params"])

    missing = [r["image_id"] for r in manifest if r["image_id"] not in pairs]
    if missing:
        print(f"WARNING: {len(missing)} images have no SSIS result and are skipped (first: {missing[0]})")
    scored = [score_image(r, pairs[r["image_id"]], params) for r in manifest if r["image_id"] in pairs]

    base = [r for r in scored if r["method"] == "base"]
    pe = [r for r in scored if r["method"] == "prompt_eng"]
    by_prompt = collections.defaultdict(list)
    for r in base:
        by_prompt[r["base_prompt_id"]].append(r)
    best = [max(rs, key=lambda r: (r["reward"], -r["seed_index"])) for rs in by_prompt.values()]

    results = [summarize("base (1 sample)", [r for r in base if r["seed_index"] == 0]),
               summarize("base (all seeds)", base),
               summarize("prompt_eng (all seeds)", pe),
               summarize("best-of-4 (base)", best)]

    splits = sorted({s for res in results for s in res["by_split"]})
    lines = [f"# Baselines on held-out prompts (`{args.set}`)", "",
             "Main score: the continuous lighting reward (sundial/reward/direction.py): R_dir in [-1, 1],",
             "or -1 when SSIS finds no shadow it trusts. 'Reward > 0' = the shadow falls on the side the prompt implies.",
             "'Old rule' = left/right/other rule with base200-tuned thresholds, for comparison ('other' counts as wrong).",
             "**Best-of-4 is selected by the same reward that scores it, so its numbers are optimistic.**", "",
             "| Method | Images | Mean reward (95% CI) | Reward > 0 (95% CI) | No shadow found | Old rule correct | "
             + " | ".join(f"Mean reward: {s}" for s in splits) + " |",
             "| --- | --- | --- | --- | --- | --- | " + " | ".join("---" for _ in splits) + " |"]
    for res in results:
        cells = [f"{res['by_split'][s]['mean_reward']:+.2f} ({res['by_split'][s]['n']})" if s in res["by_split"]
                 else "-" for s in splits]
        lines.append(
            f"| {res['method']} | {res['n']} | {res['mean_reward']:+.2f} ({res['mean_reward_ci'][0]:+.2f} to "
            f"{res['mean_reward_ci'][1]:+.2f}) | {res['positive']:.0%} ({res['positive_ci'][0]:.0%}-"
            f"{res['positive_ci'][1]:.0%}) | {res['no_shadow']:.0%} | {res['old_rule_correct']:.0%} | "
            + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (run / "results.md").write_text(text)
    (run / "results.json").write_text(json.dumps(dict(results=results, old_rule_params=params.as_dict()), indent=1))
    (run / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
    print(text)
    print(f"-> {run / 'results.md'}")


if __name__ == "__main__":
    main()