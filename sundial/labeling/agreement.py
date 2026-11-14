"""Agreement statistics. Pure python.

WHY KAPPA AND NOT PLAIN AGREEMENT
If most images are "left" or "right" and both people say "left" half the time, they agree by
chance a lot. Kappa = (observed agreement - chance agreement) / (1 - chance agreement): 1 means
perfect, 0 means no better than chance, negative means worse than chance.

WHICH KAPPA
- Cohen's kappa compares exactly two raters. We report it for each pair, which shows whether one
  person disagrees with the other two.
- Fleiss' kappa generalises the idea to any fixed number of raters per item (three here) and is
  the headline number. It treats raters as interchangeable.
- Per-category Fleiss kappa says which labels people agree on (e.g. "left" may be reliable while
  "unclear" is not).

Kappa measures how reliable the labels are; it does not choose the final labels. Final labels come
from majority vote (see finalize.py). Common reading (Landis & Koch, 1977): 0.41-0.60 moderate,
0.61-0.80 substantial, above 0.80 almost perfect.
"""
from __future__ import annotations

import collections
import math


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(counts: list[list[int]]) -> dict:
    """counts[i][j] = number of raters who put item i in category j. Every row must sum to the
    same number of raters n >= 2. Returns kappa, observed (P_bar) and chance (P_e) agreement, and
    a per-category kappa."""
    N = len(counts)
    if N == 0:
        return {"kappa": float("nan"), "p_observed": float("nan"), "p_chance": float("nan"), "per_category": []}
    n = sum(counts[0])
    if n < 2 or any(sum(r) != n for r in counts):
        raise ValueError("every item needs the same number of raters (at least 2)")
    k = len(counts[0])
    p = [sum(r[j] for r in counts) / (N * n) for j in range(k)]
    P_i = [(sum(x * x for x in r) - n) / (n * (n - 1)) for r in counts]
    P_bar = sum(P_i) / N
    P_e = sum(x * x for x in p)
    kappa = 1.0 if P_e == 1 else (P_bar - P_e) / (1 - P_e)
    per_cat = []
    for j in range(k):
        if p[j] in (0.0, 1.0):
            per_cat.append(float("nan"))
        else:
            dis = sum(r[j] * (n - r[j]) for r in counts)
            per_cat.append(1 - dis / (N * n * (n - 1) * p[j] * (1 - p[j])))
    return {"kappa": kappa, "p_observed": P_bar, "p_chance": P_e, "per_category": per_cat}


def counts_table(items: list[list[str]], categories: list[str]) -> list[list[int]]:
    """items[i] = the labels raters gave item i -> Fleiss count table."""
    idx = {c: j for j, c in enumerate(categories)}
    table = []
    for labels in items:
        row = [0] * len(categories)
        for l in labels:
            row[idx[l]] += 1
        table.append(row)
    return table


def raw_agreement(a: list, b: list) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion that, unlike the textbook normal one, stays inside [0, 1]
    and behaves at small n and near 0 or 1."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def interpret(kappa: float) -> str:
    if kappa != kappa:
        return "n/a"
    if kappa < 0:
        return "worse than chance"
    for limit, name in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if kappa <= limit:
            return name
    return "almost perfect"
