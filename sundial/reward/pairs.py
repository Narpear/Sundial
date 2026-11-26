"""What every SSIS-based reward term needs from the object-shadow pairs. Standard library only.

Pair format (one dict per object-shadow pair, as saved from SSIS; coordinates in pixels, x to the right):
    obj_score, sh_score   : SSIS confidence for the object and for its shadow
    obj_bbox              : [x0, y0, x1, y1] of the object
    obj_centre, sh_centre : [x, y] mean position of the object's / shadow's pixels
    sh_area               : shadow size (any unit, only used as a weight)
"""
from __future__ import annotations

MIN_SCORE = 0.3  # a pair counts only if SSIS's object AND shadow confidence pass it (was 0.5, SSIS's
                 # default; 0.3 chosen on the val_sd35 labels, see direction.py DETECTION SETTINGS)


def trusted(pairs: list[dict], min_score: float = MIN_SCORE) -> list[dict]:
    """The pairs where SSIS is confident about both the object and its shadow."""
    return [p for p in pairs if min(p["obj_score"], p["sh_score"]) >= min_score]


def pair_offset(pair: dict) -> float:
    """How far the shadow sits to the side of its object, in object widths (+ = to the right)."""
    x0, _, x1, _ = pair["obj_bbox"]
    width = max(x1 - x0 + 1, 1)
    return (pair["sh_centre"][0] - pair["obj_centre"][0]) / width


def shadow_found(pairs: list[dict], min_score: float = MIN_SCORE) -> bool:
    """The gate: is there at least one pair SSIS trusts, with a shadow of non-zero size?"""
    return sum(p["sh_area"] for p in trusted(pairs, min_score)) > 0
