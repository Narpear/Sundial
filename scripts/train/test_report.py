"""Test-set (or validation) report for any set of models evaluated with scripts/train/eval_val.py.

    python scripts/train/test_report.py \\
        --model Untrained=runs/rlsft_v3/test/base --model "SFT v2"=runs/rlsft_v3/test/sft \\
        --model "SFT + RL"=runs/rlsft_v3/test/rl_300 --model "VLM RL"=runs/<vlm run>/test/<tag>

Each --model LABEL=FOLDER points at the folder for the prompts WITH a direction (scores.csv + manifest.jsonl); the
no-direction results are read from FOLDER/../nodir/<folder name> when present. All models must be evaluated on the
same prompts and seeds (eval_val.py --split test: 960 test prompts x seeds 1000, 1001).

Prints:
- per model: correct side, wrong side, correct among sideways (shadow >= 0.3 object widths to one side), sideways,
  shadow found, left/right gap (object widths), mean PickScore (all images);
- paired tests, over PROMPTS (each prompt's seeds averaged, so two images of one prompt are not counted as
  independent), two-sided sign-flip test: shift of the shadow toward the correct side, and PickScore;
  each model vs the previous one and vs the first (--pairs to choose others, e.g. --pairs 1,3 2,4);
- no-direction prompts: shadow found, sideways left / right;
- correct / wrong side per prompt block (data/prompts/test.jsonl "block": in-distribution and new objects, scenes,
  light sources, wording).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_val import load, signed, summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def prompt_of(image_key: str) -> str:
    return image_key.rsplit("-n", 1)[0]


def per_prompt(rows: dict, value) -> dict:
    g = defaultdict(list)
    for k, r in rows.items():
        v = value(r)
        if v is not None:
            g[prompt_of(k)].append(v)
    return {p: st.mean(v) for p, v in g.items()}


def sign_flip(diffs, reps=20000, seed=0):
    """Two-sided paired sign-flip test of mean(diffs) = 0."""
    rng = random.Random(seed)
    obs = abs(st.mean(diffs))
    hits = sum(abs(st.mean([d * rng.choice((1, -1)) for d in diffs])) >= obs for _ in range(reps))
    return (hits + 1) / (reps + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="LABEL=FOLDER, repeatable, in table order")
    ap.add_argument("--pairs", nargs="*", default=None, help="i,j (1-based): test model j against model i")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/prompts/test.jsonl",
                    help="prompt metadata, for the per-block table")
    ap.add_argument("--reps", type=int, default=20000)
    a = ap.parse_args()
    models = []
    for spec in a.model:
        label, _, folder = spec.partition("=")
        folder = Path(folder)
        nd = folder.parent / "nodir" / folder.name
        models.append((label, load(folder), load(nd) if (nd / "scores.csv").exists() else {}))
    meta = {json.loads(l)["id"]: json.loads(l) for l in a.prompts.open()} if a.prompts.exists() else {}
    n_img = len(models[0][1])
    n_prompt = len({prompt_of(k) for k in models[0][1]})
    w = max(len(m[0]) for m in models) + 2

    print(f"PROMPTS WITH A DIRECTION: {n_prompt} prompts, {n_img} images")
    print(f"{'':{w}s}{'correct':>8} {'wrong':>6} {'corr|side':>9} {'sideways':>9} {'shadow':>7} {'gap':>6} {'PickScore':>9}")
    for label, d, nd in models:
        s = summary(d)
        ps = [r["pickscore"] for r in list(d.values()) + list(nd.values()) if r.get("pickscore") is not None]
        pst = f"{st.mean(ps):>9.2f}" if ps else f"{'-':>9}"
        print(f"{label:{w}s}{s['correct']:>8.1%} {s['wrong']:>6.1%} {s['correct_of_sideways']:>9.1%} "
              f"{s['sideways']:>9.1%} {s['shadow']:>7.0%} {s['gap']:>+6.2f} {pst}")

    if a.pairs is not None:
        pairs = [tuple(int(x) - 1 for x in p.split(",")) for p in a.pairs]
    else:
        pairs = sorted({(i - 1, i) for i in range(1, len(models))} | {(0, i) for i in range(2, len(models))})
    print("\nPAIRED TESTS over prompts (seeds averaged per prompt), two-sided sign-flip")
    for i, j in pairs:
        (la, da, nda), (lb, db, ndb) = models[i], models[j]
        A = per_prompt(da, lambda r: signed(r) or 0.0)
        B = per_prompt(db, lambda r: signed(r) or 0.0)
        ks = sorted(set(A) & set(B))
        diffs = [B[k] - A[k] for k in ks]
        p = sign_flip(diffs, a.reps)
        print(f"  shadow toward the correct side, {lb} vs {la}: {st.mean(diffs):+.3f} object widths; "
              f"better on {sum(x > 0 for x in diffs)}, worse on {sum(x < 0 for x in diffs)} of {len(ks)} prompts; "
              f"p = {p:.4f}")
        PA = per_prompt({**da, **nda}, lambda r: r.get("pickscore"))
        PB = per_prompt({**db, **ndb}, lambda r: r.get("pickscore"))
        ks = sorted(set(PA) & set(PB))
        if ks:
            diffs = [PB[k] - PA[k] for k in ks]
            print(f"  PickScore, {lb} vs {la}: {st.mean(diffs):+.3f} over {len(ks)} prompts; "
                  f"p = {sign_flip(diffs, a.reps):.4f}")

    if any(nd for _, _, nd in models):
        print("\nNO DIRECTION ASKED")
        for label, _, nd in models:
            if not nd:
                continue
            f = [r["offset"] for r in nd.values() if r["offset"] is not None]
            print(f"  {label:{w}s}shadow found {len(f) / len(nd):.1%} of {len(nd)} images; sideways shadows: "
                  f"left {sum(o <= -0.3 for o in f)}, right {sum(o >= 0.3 for o in f)}")

    if meta:
        print("\nBY PROMPT BLOCK (prompts with a direction): correct / wrong side")
        blocks = sorted({meta[prompt_of(k)]["block"] for k in models[0][1] if prompt_of(k) in meta})
        for b in blocks:
            cells = []
            for label, d, _ in models:
                sub = {k: r for k, r in d.items() if meta.get(prompt_of(k), {}).get("block") == b}
                s = summary(sub)
                cells.append(f"{label}: {s['correct']:.0%} / {s['wrong']:.0%}")
            n = sum(1 for k in models[0][1] if meta.get(prompt_of(k), {}).get("block") == b)
            print(f"  {b:14s}(n={n:4d})  " + "   ".join(cells))


if __name__ == "__main__":
    main()
