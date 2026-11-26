"""R_cons: do all the shadows lean the same way? Standard library only.

For each trusted pair i (pairs.py): a_i = shadow area, d_i = offset (shadow centre - object centre) / object
width, + = to the right.

    total = sum a_i |d_i|        net = | sum a_i d_i |

legacy   R_cons = net / total
         One pair always gives 1, so on single-object prompts it is a constant bonus for having any shadow,
         and on two-object prompts drawing only one object scores the maximum. Two shadows almost directly
         under their objects with tiny opposite offsets score ~0, like truly opposite shadows; all d_i = 0 is 0/0.

v2       (default) fewer than 2 trusted pairs: 0
         otherwise R_cons = 1 - (total - net) / (total + eps),   eps = cons_eps_frac * sum a_i
         In [0, 1]: all offsets agree -> 1, strongly opposite -> towards 0, tiny offsets -> towards 1 (overhead
         light is not punished), never divides by zero.

R_cons needs no requested side, so it also scores prompts that ask for none. No trusted pair is the gate's
case (combine.py), not R_cons's.
"""
from __future__ import annotations

from sundial.reward.pairs import MIN_SCORE, pair_offset, trusted

CONS_EPS_FRAC = 0.05


def _sums(kept: list[dict]) -> tuple[float, float, float]:
    """(total, net, shadow area) over the given pairs."""
    total = sum(p["sh_area"] * abs(pair_offset(p)) for p in kept)
    net = abs(sum(p["sh_area"] * pair_offset(p) for p in kept))
    return total, net, sum(p["sh_area"] for p in kept)


def r_cons_legacy(pairs: list[dict], min_score: float = MIN_SCORE) -> float:
    """net / total. Returns 0 with no trusted pair and 1 when no shadow leans at all (the 0/0 case)."""
    kept = trusted(pairs, min_score)
    if not kept:
        return 0.0
    total, net, _ = _sums(kept)
    return 1.0 if total <= 0 else net / total


def r_cons_v2(pairs: list[dict], min_score: float = MIN_SCORE, eps_frac: float = CONS_EPS_FRAC) -> float:
    """1 - (total - net) / (total + eps), or 0 with fewer than two trusted pairs."""
    kept = trusted(pairs, min_score)
    if len(kept) < 2:
        return 0.0
    total, net, area = _sums(kept)
    eps = eps_frac * area
    if total + eps <= 0:          # only when every shadow has zero area
        return 0.0
    return 1.0 - (total - net) / (total + eps)


def r_cons(pairs: list[dict], mode: str = "v2", min_score: float = MIN_SCORE,
           eps_frac: float = CONS_EPS_FRAC) -> float:
    if mode == "legacy":
        return r_cons_legacy(pairs, min_score)
    if mode == "v2":
        return r_cons_v2(pairs, min_score, eps_frac)
    raise ValueError(f"unknown cons_mode {mode!r}")
