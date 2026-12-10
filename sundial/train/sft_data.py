"""SFT examples from the model's own images, labelled by where the shadow actually fell (relabel + mirror).

An image generated for "... light from the left" whose shadow SSIS finds clearly on the LEFT is a correct
example of "... light from the right": we keep the image and swap the words in its prompt. Each kept example
is also mirrored (image flipped, left<->right swapped again), so every scene appears with both words and the
only way to fit the data is to read the word.

Kept only when the side is unambiguous: SSIS finds a trusted pair, the area-weighted offset is at least
CLEAR object widths (2x the reward's TAU), and every trusted pair leans the same way (two-object scenes).
"""
from __future__ import annotations

from sundial.reward.direction import TAU, unmirror
from sundial.reward.pairs import MIN_SCORE, pair_offset, trusted
from sundial.train.datasets import swap_direction

CLEAR = 2 * TAU   # 0.3 object widths


def clear_offset(pairs: list[dict], mirror_pairs: list[dict] | None, width: int,
                 clear: float = CLEAR, min_score: float = MIN_SCORE) -> float | None:
    """The image's shadow offset (+ = shadow to the right) if its side is unambiguous, else None."""
    kept = trusted(pairs, min_score)
    if not kept and mirror_pairs:
        kept = trusted([unmirror(q, width) for q in mirror_pairs], min_score)
    total = sum(p["sh_area"] for p in kept)
    if not kept or total <= 0:
        return None
    offs = [pair_offset(p) for p in kept]
    if not (all(o > 0 for o in offs) or all(o < 0 for o in offs)):
        return None   # shadows disagree
    off = sum(p["sh_area"] * o for p, o in zip(kept, offs)) / total
    return off if abs(off) >= clear else None


def light_side(offset: float) -> str:
    """The light is on the side opposite the shadow."""
    return "left" if offset > 0 else "right"


def relabel(row: dict, offset: float) -> dict:
    """The prompt that is true of this image: unchanged if the shadow fell where asked, else words swapped."""
    side = light_side(offset)
    out = dict(row) if row["direction"] == side else swap_direction(row)
    return {**out, "relabelled": row["direction"] != side, "source_id": row["id"]}


def mirrored(example: dict) -> dict:
    """The example for the horizontally flipped image."""
    return {**swap_direction(example), "mirrored": True}
