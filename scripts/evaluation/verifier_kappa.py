"""Cohen's kappa: SSIS (through the direction reward's offset) vs the human labels, left / right / other.

    python scripts/evaluation/verifier_kappa.py --run val_sd35

Reads results/<run>/pairs.jsonl and data/final/<run>/final_labels.jsonl; prints and writes results/<run>/kappa.md.
SSIS says a side when |offset| > DEAD_ZONE, otherwise "other" (which includes: no shadow found).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.labeling import simple  # noqa: E402
from sundial.labeling.agreement import cohen_kappa  # noqa: E402
from sundial.reward.direction import measured_offset  # noqa: E402

DEAD_ZONE = 0.1


def ssis_label(pairs: tuple[list[dict], list[dict] | None, int | None]) -> str:
    """pairs = (image's pairs, mirrored image's pairs or None, image width or None), scored like the reward."""
    own, mirror, width = pairs
    offset = measured_offset(own, mirror if width is not None else None, width)
    if offset is None or abs(offset) <= DEAD_ZONE:
        return "other"
    return "left" if offset > 0 else "right"  # shadow to the right -> light from the left


def bootstrap_ci(a: list, b: list, iters: int = 2000) -> tuple[float, float]:
    rng, n, ks = random.Random(0), len(a), []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        ks.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
    ks.sort()
    return ks[int(0.025 * iters)], ks[int(0.975 * iters) - 1]


def same(a: list, b: list) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def report(name: str, finals: list[dict], pairs: dict[str, list[dict]]) -> str:
    done = [r for r in finals if r["final_label"]]
    human = [simple(r["final_label"]) for r in done]
    ssis = [ssis_label(pairs[r["source_image_id"]]) for r in done]
    lo, hi = bootstrap_ci(human, ssis)
    lines = [f"# SSIS vs human labels (`{name}`)", "",
             f"Left / right / other; SSIS says a side when |offset| > {DEAD_ZONE}. Images without a final label: {len(finals) - len(done)}.", "",
             "| Compared | Images | Cohen's kappa | Same answer |", "| --- | --- | --- | --- |",
             f"| **SSIS vs final label** | {len(done)} | **{cohen_kappa(human, ssis):.2f}** (95% CI {lo:.2f}-{hi:.2f}) | {same(human, ssis):.0%} |"]
    for what, keep in (("prompts with a direction", True), ("prompts without a direction", False)):
        idx = [i for i, r in enumerate(done) if bool(r["direction"]) == keep]
        if idx:
            a, b = [human[i] for i in idx], [ssis[i] for i in idx]
            lines.append(f"| SSIS vs final label, {what} | {len(idx)} | {cohen_kappa(a, b):.2f} | {same(a, b):.0%} |")
    people = sorted({p for r in finals for p in r["labels"]})
    by = {p: {r["source_image_id"]: simple(r["labels"][p]) for r in finals if r["labels"].get(p)} for p in people}
    for p in people:
        a, b = list(by[p].values()), [ssis_label(pairs[i]) for i in by[p]]
        lines.append(f"| SSIS vs {p} | {len(a)} | {cohen_kappa(a, b):.2f} | {same(a, b):.0%} |")
    for p, q in combinations(people, 2):
        ids = [i for i in by[p] if i in by[q]]
        a, b = [by[p][i] for i in ids], [by[q][i] for i in ids]
        lines.append(f"| {p} vs {q} | {len(ids)} | {cohen_kappa(a, b):.2f} | {same(a, b):.0%} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="val_sd35")
    a = ap.parse_args()
    out = Path("results") / a.run
    rows = [json.loads(l) for l in (out / "pairs.jsonl").open()]
    flipped = {r["image_id"]: (r["pairs"], r["hw"][1]) for r in rows if r["flipped"]}
    pairs = {r["image_id"]: (r["pairs"], *flipped.get(r["image_id"], (None, None))) for r in rows if not r["flipped"]}
    finals = [json.loads(l) for l in (Path("data/final") / a.run / "final_labels.jsonl").open()]
    text = report(a.run, finals, pairs)
    (out / "kappa.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
