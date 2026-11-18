"""SSIS object-shadow pairs -> "left" / "right" / "other". Pure Python (no numpy), so it runs and is
tested in every environment.

Input is one line of pairs.jsonl (written by ssis_detect.py): {"hw": [H, W], "pairs": [...]}, each
pair with scores, areas (fraction of the image), centres, bboxes and a contact point, in pixel
coordinates with x to the right and y DOWN (sundial/conventions.py).

For each pair:
  foot   = where the object meets the ground: `contact` (mean of the bottom 10% of the object mask,
           the smoke-test rule) or, with contact="centre", the object's mask-centre x at its bbox
           bottom (fixes wide objects such as benches, where the bottom band is one leg)
  v      = shadow centre - foot          (where the shadow falls)
  light  = -v / |v|                      (where the light comes from)
A pair is used only if min(object score, shadow score) >= conf_th, the shadow covers at least
min_shadow_area of the image, |v| >= min_len * image width, and (fallback, off by default)
|v_x| >= min_rel_offset * object bbox width: a cast shadow sticks out to one side of its object,
while the soft blob under an object in overcast light sits beneath it.

The used pairs are combined by a confidence-weighted mean of unit vectors (no 180-degree wraparound).
Then:
  no usable pair                                  -> other ("no_pair")
  resultant length < min_agree (pairs disagree)   -> other ("disagree")
  |x| of the combined direction < min_horiz       -> other ("vertical": shadow toward/away from camera)
  otherwise the side of x: x < 0 -> "left", x > 0 -> "right"
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

LABELS = ("left", "right", "other")


@dataclass(frozen=True)
class Params:
    conf_th: float = 0.3          # smoke-test defaults
    min_shadow_area: float = 0.001
    min_len: float = 0.02
    min_horiz: float = 0.0
    min_agree: float = 0.0
    contact: str = "band"         # "band" | "centre"
    min_rel_offset: float = 0.0   # fallback shape check; 0 = off

    def as_dict(self) -> dict:
        return asdict(self)


def foot(pair: dict, mode: str) -> tuple[float, float]:
    if mode == "band":
        return tuple(pair["contact"])
    if mode == "centre":
        return (pair["obj_centre"][0], float(pair["obj_bbox"][3]))
    raise ValueError(f"unknown contact mode {mode!r}")


def pair_light(pair: dict, mode: str) -> tuple[tuple[float, float] | None, float]:
    """Unit light vector of one pair (None if the shadow sits exactly on the foot) and |v| in px."""
    fx, fy = foot(pair, mode)
    vx, vy = pair["sh_centre"][0] - fx, pair["sh_centre"][1] - fy
    n = math.hypot(vx, vy)
    return ((-vx / n, -vy / n) if n > 0 else None), n


def classify(record: dict, p: Params = Params()) -> dict:
    W = record["hw"][1]
    used = []
    for pair in record["pairs"]:
        conf = min(pair["obj_score"], pair["sh_score"])
        light, length = pair_light(pair, p.contact)
        if conf < p.conf_th or pair["sh_area"] < p.min_shadow_area or light is None or length < p.min_len * W:
            continue
        obj_w = pair["obj_bbox"][2] - pair["obj_bbox"][0] + 1
        if abs(light[0]) * length < p.min_rel_offset * obj_w:
            continue
        used.append((conf, light))
    out = dict(n_pairs=len(record["pairs"]), n_used=len(used), light=None, resultant=None)
    if not used:
        return dict(out, label="other", reason="no_pair")
    wsum = sum(c for c, _ in used)
    mx = sum(c * l[0] for c, l in used) / wsum
    my = sum(c * l[1] for c, l in used) / wsum
    r = math.hypot(mx, my)
    out["resultant"] = r
    if r == 0 or r < p.min_agree:
        return dict(out, label="other", reason="disagree")
    ux, uy = mx / r, my / r
    out["light"] = (ux, uy)
    if abs(ux) < p.min_horiz or ux == 0:
        return dict(out, label="other", reason="vertical")
    return dict(out, label="left" if ux < 0 else "right", reason="ok")


def mirror(record: dict) -> dict:
    """The record of the horizontally mirrored image (for tests; real mirrors are re-detected by SSIS)."""
    W = record["hw"][1]

    def fx(pt):
        return [W - 1 - pt[0], pt[1]]

    def fb(b):
        return [W - 1 - b[2], b[1], W - 1 - b[0], b[3]]

    pairs = [dict(q, contact=fx(q["contact"]), obj_centre=fx(q["obj_centre"]), sh_centre=fx(q["sh_centre"]),
                  obj_bbox=fb(q["obj_bbox"]), sh_bbox=fb(q["sh_bbox"])) for q in record["pairs"]]
    return dict(record, pairs=pairs)
