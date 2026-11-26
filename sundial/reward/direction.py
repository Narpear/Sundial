"""The direction part of the lighting reward, from SSIS's object-shadow pairs. Standard library only.

THE IDEA
SSIS finds objects and their shadows. If the light comes from the left, shadows fall to the right of
their objects. We measure how far each shadow sits to the side of its object, in object widths, and
check that it is on the side the prompt asked for. Only the SIDE counts, not the length.

    offset  d = (shadow centre x - object centre x) / object width     for each pair SSIS trusts,
                averaged over pairs, weighted by shadow area              (+ = shadow to the right)
    R_dir     = clip(s * d / TAU, -1, 1)
                s = +1 if the prompt asks for light from the left (shadow expected on the right)
                    -1 if it asks for light from the right

    shadow clearly on the requested side (|d| >= TAU)  -> +1, however long it is
    blob sitting under the object (d about 0)          -> about 0   (no direction to judge)
    shadow clearly on the wrong side                   -> -1

WHY TAU (direction only, no reward for length)
The earlier version, clip(s * d, -1, 1), grew with shadow length up to one object width, so it pushed
the model toward long shadows, which the task does not ask for. TAU = 0.15 object widths is the lean
at which a shadow clearly has a side; past it the reward is flat. Near d = 0 it stays proportional, so a
blob under the object still gets about 0. On val_sd35 (people's labels, cutoff 0.3, mirror fallback) the
average reward is +0.53 for images that follow the prompt and -0.73 for the opposite side (gap 1.26,
was 0.58 with the earlier version); on base200 +0.75 / -0.88 (gap 1.63, was 0.72). The results barely
change for TAU between 0.1 and 0.2.

THE GATE
For a prompt WITH a direction, if SSIS finds no pair it trusts there is no shadow to judge and the
reward is NO_SHADOW (-1).

PROMPTS WITHOUT A DIRECTION
direction_reward gives them 0 (shadow or not): there is no side to compare against. combine.py decides
what they get in training (the gate, R_cons, R_pref).

DETECTION SETTINGS (chosen on the val_sd35 labels, checked once on base200)
- MIN_SCORE = 0.3 (was 0.5; set in pairs.py): on val_sd35, missed shadows on clear images fell from 18 to
  7 of 92 with no new wrong sides; on base200 from 13 to 7 of 103, with 3 more wrong sides, all small.
- Mirror fallback: if the image has no trusted pair, use SSIS's pairs from the left-right mirrored image,
  mapped back (`mirror_pairs`, `width`). It recovers a few more missed shadows (7 -> 5 on val_sd35,
  7 -> 3 on base200), and costs a second SSIS call only for images where the first found nothing.

This module is the gate and R_dir. The other terms: consistency.py (R_cons), preference.py (R_pref);
combine.py weights them into the one number training uses. Pair format and shared helpers: pairs.py.
"""
from __future__ import annotations

from sundial.reward.pairs import MIN_SCORE, pair_offset, trusted  # noqa: F401  (re-exported: other code imports them from here)

TAU = 0.15        # offset (object widths) at which a shadow clearly has a side; R_dir is flat beyond it
NO_SHADOW = -1.0  # reward when a prompt asks for a direction and SSIS finds no pair it trusts
_SIGN = {"left": 1.0, "right": -1.0}  # light from the left -> shadow expected on the right (+x)


def shadow_offset(pairs: list[dict], min_score: float = MIN_SCORE) -> float | None:
    """Area-weighted offset over the trusted pairs; None if there is no trusted pair."""
    kept = trusted(pairs, min_score)
    total_area = sum(p["sh_area"] for p in kept)
    if not kept or total_area <= 0:
        return None
    return sum(p["sh_area"] * pair_offset(p) for p in kept) / total_area


def unmirror(pair: dict, width: int) -> dict:
    """A pair detected on the left-right mirrored image, in the original image's coordinates."""
    q = dict(pair)
    x0, y0, x1, y1 = pair["obj_bbox"]
    q["obj_bbox"] = [width - 1 - x1, y0, width - 1 - x0, y1]
    q["obj_centre"] = [width - 1 - pair["obj_centre"][0], pair["obj_centre"][1]]
    q["sh_centre"] = [width - 1 - pair["sh_centre"][0], pair["sh_centre"][1]]
    return q


def measured_offset(pairs: list[dict], mirror_pairs: list[dict] | None = None, width: int | None = None,
                    min_score: float = MIN_SCORE) -> float | None:
    """The image's offset; if it has no trusted pair, the mirrored image's (mapped back), if given."""
    offset = shadow_offset(pairs, min_score)
    if offset is None and mirror_pairs is not None:
        if width is None:
            raise ValueError("width is needed to map mirrored pairs back")
        offset = shadow_offset([unmirror(q, width) for q in mirror_pairs], min_score)
    return offset


def light_score(offset: float | None) -> float:
    """Where the light comes from, as a number: +1 = clearly from the right, -1 = clearly from the
    left, 0 = no side (or no shadow). The light is on the side opposite the shadow.

    For analysis (e.g. ranking images against people's votes); not scaled by TAU, so it keeps the
    graded lean. Training uses r_dir."""
    if offset is None:
        return 0.0
    return max(-1.0, min(1.0, -offset))


def r_dir(offset: float, direction: str, tau: float = TAU) -> float:
    """Whether the shadow is on the side the requested light implies, in [-1, 1]: clip(s * d / tau).

    +1 once the shadow leans at least `tau` object widths the right way, -1 the wrong way, in between
    proportional (a blob under the object is about 0). Longer shadows earn nothing extra."""
    if direction not in _SIGN:
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    return max(-1.0, min(1.0, _SIGN[direction] * offset / tau))


def direction_reward(pairs: list[dict], direction: str | None, min_score: float = MIN_SCORE,
                     mirror_pairs: list[dict] | None = None, width: int | None = None,
                     tau: float = TAU) -> dict:
    """The gate and R_dir for one image. Pass `mirror_pairs` (SSIS on the mirrored image) and the image
    `width` to use the mirror fallback; it is only needed when `pairs` has no trusted pair.

    direction None (no side asked): reward 0, shadow or not (these prompts are not trained on).

    Returns {"reward", "r_dir", "offset", "shadow_found", "n_pairs", "n_used"}. "reward" is the number
    training uses; the rest is kept for logging and analysis."""
    offset = measured_offset(pairs, mirror_pairs, width, min_score)
    info = {"offset": offset, "shadow_found": offset is not None, "n_pairs": len(pairs),
            "n_used": len(trusted(pairs, min_score)), "r_dir": None}
    if direction is None:
        return {**info, "reward": 0.0}
    if offset is None:
        return {**info, "reward": NO_SHADOW}
    info["r_dir"] = r_dir(offset, direction, tau)
    return {**info, "reward": info["r_dir"]}