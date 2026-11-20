"""The direction part of the lighting reward, from SSIS's object-shadow pairs. Standard library only.

THE IDEA
SSIS finds objects and their shadows. If the light comes from the left, shadows fall to the right of
their objects, and the further they stretch sideways, the clearer the direction. So we measure how far
each shadow sits to the side of its object, in object widths, and compare that with the side the
prompt asked for.

    offset  = (shadow centre x - object centre x) / object width      for each pair SSIS trusts
              averaged over pairs, weighted by shadow area             (+ = shadow to the right)
    R_dir   = clip(sign * offset, -1, 1)
              sign = +1 if the prompt asks for light from the left (shadow expected on the right)
                     -1 if it asks for light from the right

    a long shadow on the requested side   -> about +1
    a blob sitting under the object       -> about 0   (overcast / diffuse light: no direction)
    a shadow on the wrong side            -> negative

WHY A NUMBER AND NOT LEFT / RIGHT / OTHER
How clearly an image shows a side is a spectrum. Cutting it into categories needs thresholds, and on
our labels (base200) every threshold traded false sides for missed sides (see data/verifier/). The
number needs no threshold except SSIS's own confidence cutoff (0.5).

THE GATE: if SSIS finds no pair it trusts, there is no shadow to measure and the reward is NO_SHADOW
(-1). Prompts with no direction get 0 when a shadow is found (nothing to compare against) and -1 when
none is.

Not included yet (from the proposal's R = gate * (alpha R_dir + beta R_cons) + gamma R_pref):
R_cons (do several shadows agree?) and R_pref (image quality). This module is the gate and R_dir.

Pair format (one dict per object-shadow pair, as saved from SSIS; coordinates in pixels, x to the right):
    obj_score, sh_score : SSIS confidence for the object and for its shadow
    obj_bbox            : [x0, y0, x1, y1] of the object
    obj_centre, sh_centre : [x, y] mean position of the object's / shadow's pixels
    sh_area             : shadow size (any unit, only used as a weight)
"""
from __future__ import annotations

MIN_SCORE = 0.5   # SSIS's default confidence cutoff; a pair counts only if object AND shadow pass it
NO_SHADOW = -1.0  # reward when SSIS finds no pair it trusts
_SIGN = {"left": 1.0, "right": -1.0}  # light from the left -> shadow expected on the right (+x)


def trusted(pairs: list[dict], min_score: float = MIN_SCORE) -> list[dict]:
    """The pairs where SSIS is confident about both the object and its shadow."""
    return [p for p in pairs if min(p["obj_score"], p["sh_score"]) >= min_score]


def pair_offset(pair: dict) -> float:
    """How far the shadow sits to the side of its object, in object widths (+ = to the right)."""
    x0, _, x1, _ = pair["obj_bbox"]
    width = max(x1 - x0 + 1, 1)
    return (pair["sh_centre"][0] - pair["obj_centre"][0]) / width


def shadow_offset(pairs: list[dict], min_score: float = MIN_SCORE) -> float | None:
    """Area-weighted offset over the trusted pairs; None if there is no trusted pair."""
    kept = trusted(pairs, min_score)
    total_area = sum(p["sh_area"] for p in kept)
    if not kept or total_area <= 0:
        return None
    return sum(p["sh_area"] * pair_offset(p) for p in kept) / total_area


def light_score(offset: float | None) -> float:
    """Where the light comes from, as a number: +1 = clearly from the right, -1 = clearly from the
    left, 0 = no side (or no shadow). The light is on the side opposite the shadow."""
    if offset is None:
        return 0.0
    return max(-1.0, min(1.0, -offset))


def r_dir(offset: float, direction: str) -> float:
    """How well the measured shadow matches the requested light side, in [-1, 1]."""
    if direction not in _SIGN:
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    return max(-1.0, min(1.0, _SIGN[direction] * offset))


def direction_reward(pairs: list[dict], direction: str | None, min_score: float = MIN_SCORE) -> dict:
    """The gate and R_dir for one image.

    Returns {"reward", "r_dir", "offset", "shadow_found", "n_pairs", "n_used"}. "reward" is the number
    training uses; the rest is kept for logging and analysis."""
    offset = shadow_offset(pairs, min_score)
    info = {"offset": offset, "shadow_found": offset is not None, "n_pairs": len(pairs),
            "n_used": len(trusted(pairs, min_score)), "r_dir": None}
    if offset is None:
        return {**info, "reward": NO_SHADOW}
    if direction is None:
        return {**info, "reward": 0.0}
    info["r_dir"] = r_dir(offset, direction)
    return {**info, "reward": info["r_dir"]}