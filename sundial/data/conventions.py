"""Coordinate and direction conventions shared by every module.

Image coordinates: +x points right, +y points down (row index), origin at the top-left.

A *light vector* is a unit 2D vector pointing from the scene toward the light, as seen in the
image plane. "Sunlight from the left" means the light vector is (-1, 0), so shadows fall to the
right, along (+1, 0).

A *direction* is the side the light comes from: "left", "right", or None when the prompt does
not specify one. Shadow-phrased prompts ("its shadow falls to the left") are stored by the side
the LIGHT comes from (here "right"), so every downstream module uses one convention.
"""
from __future__ import annotations

import math

DIRECTIONS = ("left", "right")

_LIGHT_VECTORS = {
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
}


def opposite(direction: str) -> str:
    """The side opposite `direction` (where the shadow falls)."""
    if direction == "left":
        return "right"
    if direction == "right":
        return "left"
    raise ValueError(f"unknown direction {direction!r}")


def light_vector(direction: str | None) -> tuple[float, float] | None:
    """Target light vector for a direction, or None for prompts with no direction."""
    if direction is None:
        return None
    try:
        return _LIGHT_VECTORS[direction]
    except KeyError:
        raise ValueError(f"unknown direction {direction!r}") from None


def angle_deg(v: tuple[float, float]) -> float:
    """Angle of a vector in image coordinates, degrees in (-180, 180]; 0 = right, 90 = down."""
    return math.degrees(math.atan2(v[1], v[0]))


def angular_error_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Unsigned angle between two vectors, in degrees [0, 180]."""
    na = math.hypot(*a)
    nb = math.hypot(*b)
    if na == 0 or nb == 0:
        raise ValueError("zero-length vector")
    c = (a[0] * b[0] + a[1] * b[1]) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))
