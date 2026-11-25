"""Cohen's kappa: SSIS (via the direction reward's offset) vs human labels, left / right / other.

  python scripts/ssis_kappa.py val_sd35     # reads data/verifier/<set>/pairs.jsonl + data/final/<set>/final_labels.jsonl
"""
import json
import random
import sys
from itertools import combinations

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from sundial.labeling import simple
from sundial.labeling.agreement import cohen_kappa
from sundial.reward.direction import shadow_offset

DZ = 0.1


def ssis_label(pairs):
    o = shadow_offset(pairs)
    if o is None or abs(o) <= DZ:
        return "other"
    return "left" if o > 0 else "right"     # shadow to the right -> light from the left


def boot(a, b, iters=2000):
    rng, n, ks = random.Random(0), len(a), []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        ks.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
    ks.sort()
    return ks[int(0.025 * iters)], ks[int(0.975 * iters) - 1]


for name in sys.argv[1:]:
    P = {}
    for l in open(f"data/verifier/{name}/pairs.jsonl"):
        r = json.loads(l)
        if not r["flipped"]:
            P[r["image_id"]] = r["pairs"]
    F = [json.loads(l) for l in open(f"data/final/{name}/final_labels.jsonl")]
    print(f"\n== {name}")
    fin = [r for r in F if r["final_label"]]
    h = [simple(r["final_label"]) for r in fin]
    s = [ssis_label(P[r["label_id"]]) for r in fin]
    lo, hi = boot(h, s)
    agree = sum(x == y for x, y in zip(h, s)) / len(h)
    print(f"SSIS vs final label: kappa {cohen_kappa(h, s):.2f} (95% CI {lo:.2f}-{hi:.2f}), "
          f"same answer {agree:.0%}, n={len(h)} (unresolved images left out: {len(F) - len(fin)})")
    people = sorted({p for r in F for p in r["labels"]})
    for p in people:
        rows = [r for r in F if r["labels"].get(p)]
        print(f"  SSIS vs {p:8s}: kappa {cohen_kappa([simple(r['labels'][p]) for r in rows], [ssis_label(P[r['label_id']]) for r in rows]):.2f}")
    for a, b in combinations(people, 2):
        rows = [r for r in F if r["labels"].get(a) and r["labels"].get(b)]
        print(f"  {a} vs {b}: kappa {cohen_kappa([simple(r['labels'][a]) for r in rows], [simple(r['labels'][b]) for r in rows]):.2f}")
