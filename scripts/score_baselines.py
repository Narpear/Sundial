"""Score the baseline images with the SSIS verifier rule. Pure Python, runs on any laptop.

    python scripts/score_baselines.py --set heldout_v1

Needs runs/baselines/<set>/manifest.jsonl (from sundial/baselines/modal_generate.py) and
data/verifier/<set>/pairs.jsonl (from `modal run sundial/verifier/modal_app.py --step detect --set <set>`).
Uses the thresholds tuned on base200 (data/verifier/base200/report.json).

Per image: the rule's label (left / right / other). Correct = label equals the requested side, so
"other" counts as wrong. Reward = cos(light, target side) for a left/right call, 0 for "other".

Methods:
  base (1 sample)      seed 0 of each prompt as written
  base (all seeds)     all 4 seeds: the same baseline with a tighter interval
  prompt_eng           all 4 seeds of the engineered prompts
  best-of-4            per prompt, the "base" seed with the highest reward (ties: lowest seed)
CAVEAT: best-of-4 is picked by the same verifier that scores it, so its number is optimistic.
Writes runs/baselines/<set>/results.md and results.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.labeling.agreement import wilson_ci  # noqa: E402
from sundial.verifier.rule import Params, classify  # noqa: E402


def score_image(row, rec, params):
    res = classify(rec, params)
    target = -1.0 if row["direction"] == "left" else 1.0
    reward = res["light"][0] * target if res["label"] in ("left", "right") else 0.0
    return dict(row, verifier=res["label"], reason=res["reason"], reward=reward,
                correct=res["label"] == row["direction"])


def summarize(name, rows):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson_ci(k, n)
    other = sum(r["verifier"] == "other" for r in rows)
    by_split = {}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["split"]].append(r)
    for split, rs in sorted(groups.items()):
        ks = sum(r["correct"] for r in rs)
        by_split[split] = dict(n=len(rs), correct=ks, acc=ks / len(rs))
    return dict(method=name, n=n, correct=k, acc=k / n if n else float("nan"), ci=[lo, hi],
                other_rate=other / n if n else float("nan"), by_split=by_split)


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
    best = []
    by_prompt = collections.defaultdict(list)
    for r in base:
        by_prompt[r["base_prompt_id"]].append(r)
    for rs in by_prompt.values():
        best.append(max(rs, key=lambda r: (r["reward"], -r["seed_index"])))

    results = [summarize("base (1 sample)", [r for r in base if r["seed_index"] == 0]),
               summarize("base (all seeds)", base),
               summarize("prompt_eng (all seeds)", pe),
               summarize("best-of-4 (base)", best)]

    splits = sorted({s for res in results for s in res["by_split"]})
    lines = [f"# Baselines on held-out prompts (`{args.set}`), scored by the SSIS verifier", "",
             f"Verifier thresholds: tuned on base200 ({params.as_dict()}).",
             "Correct = the verifier's side equals the requested side; 'other' counts as wrong.",
             "**Best-of-4 is selected by the same verifier that scores it, so its number is optimistic.**", "",
             "| Method | Images | Correct | 95% CI | Verifier says other | " + " | ".join(splits) + " |",
             "| --- | --- | --- | --- | --- | " + " | ".join("---" for _ in splits) + " |"]
    for res in results:
        cells = [f"{res['by_split'][s]['acc']:.0%} ({res['by_split'][s]['n']})" if s in res["by_split"] else "-"
                 for s in splits]
        lines.append(f"| {res['method']} | {res['n']} | {res['acc']:.0%} | {res['ci'][0]:.0%}-{res['ci'][1]:.0%} | "
                     f"{res['other_rate']:.0%} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (run / "results.md").write_text(text)
    (run / "results.json").write_text(json.dumps(dict(results=results, params=params.as_dict()), indent=1))
    (run / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
    print(text)
    print(f"-> {run / 'results.md'}")


if __name__ == "__main__":
    main()