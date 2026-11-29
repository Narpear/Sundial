"""LGTM (Morita et al., 2026, arXiv:2603.24086): helpers for the local channel sweep and blob diagnosis.

THE LGTM RUNS THEMSELVES are in sundial/baselines/modal_lgtm.py (SD3.5) and modal_lgtm_sdxl.py (SDXL).
This module gives scripts/baselines/lgtm_channel_sweep.py and scripts/baselines/lgtm_diagnose.py the same edit without Modal;
tests/test_lgtm.py checks that its point mask and noise edit match those two scripts.

    mask   m(i, j) = max(0, 1 - d(i, j) / r)      1 at the light, fading to 0 at distance r   (Eq. 3)
    edit   z[channel] = z[channel] * (1 + s * m)  s = strength; the paper has s = 1           (Eq. 4)

shape="point" puts the light at the middle of the requested edge (what the LGTM runs use); shape="line" uses
the whole edge. `radius` is a fraction of the image width. Channels are 0-based: the paper's "channel 1" of
SDXL is index 0. SD3.5 has 16 channels and none was published, hence the sweep.

Only apply_lgtm needs torch; only the image statistics need Pillow.
"""
from __future__ import annotations

import math
import re

SHAPES = ("line", "point")


# ------------------------------------------------------------------ the mask (standard library)

def light_mask(height: int, width: int, direction: str, radius: float = 0.5, shape: str = "line") -> list[list[float]]:
    """Eq. 3 on the latent grid. `radius` is a fraction of the width. Returns height x width values in [0, 1]."""
    if direction not in ("left", "right"):
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")
    if radius <= 0:
        raise ValueError("radius must be positive")
    r = radius * width
    src_x = 0.0 if direction == "left" else width - 1.0
    src_y = (height - 1) / 2
    rows = []
    for i in range(height):
        row = []
        for j in range(width):
            d = abs(j - src_x) if shape == "line" else math.hypot(j - src_x, i - src_y)
            row.append(max(0.0, 1.0 - d / r))
        rows.append(row)
    return rows


# ------------------------------------------------------------------ prompts (standard library)

_SIDE = re.compile(r"\b(left|right)\b")


def strip_direction_clause(prompt: str) -> str:
    """'a photo of a bear on a sandy beach, sunlight coming from the left' -> 'a photo of a bear on a
    sandy beach'. Every direction prompt in data/prompts ends with ', <clause naming left/right>'.
    Prompts without such a clause are returned unchanged."""
    head, sep, tail = prompt.rpartition(", ")
    if sep and _SIDE.search(tail) and not _SIDE.search(head):
        return head
    return prompt


# ------------------------------------------------------------------ noise (needs torch)

def apply_lgtm(noise, direction: str | None, channel: int, radius: float = 0.5, shape: str = "line",
               strength: float = 1.0):
    """Eq. 4: boost one channel of the noise inside the light mask, z * (1 + strength * m).
    No direction -> unchanged."""
    import torch
    if direction is None:
        return noise
    _, c, h, w = noise.shape
    if not 0 <= channel < c:
        raise ValueError(f"channel must be in 0..{c - 1}, got {channel}")
    m = torch.tensor(light_mask(h, w, direction, radius, shape), dtype=torch.float32, device=noise.device)
    out = noise.clone()
    out[:, channel] = (noise[:, channel].float() * (1 + strength * m)).to(noise.dtype)
    return out


# ------------------------------------------------------------------ channel analysis (standard library)

def brightness_asymmetry(image) -> float:
    """Mean brightness of the left half minus the right half, 0-255 scale (a PIL image)."""
    from PIL import ImageStat
    g = image.convert("L")
    w, h = g.size
    left = ImageStat.Stat(g.crop((0, 0, w // 2, h))).mean[0]
    right = ImageStat.Stat(g.crop((w - w // 2, 0, w, h))).mean[0]
    return left - right


def saturated_fraction(image, side: str, dark: int = 8, bright: int = 247) -> float:
    """Share of pixels in the `side` half that are almost pure black or white: the blob artifact."""
    g = image.convert("L")
    w, h = g.size
    box = (0, 0, w // 2, h) if side == "left" else (w - w // 2, 0, w, h)
    hist = g.crop(box).histogram()
    return (sum(hist[:dark + 1]) + sum(hist[bright:])) / max(sum(hist), 1)


def channel_scores(asym: dict[tuple[int, str], list[float]]) -> list[dict]:
    """asym[(channel, direction)] = brightness asymmetry per prompt. A channel that carries light makes
    the image brighter on the side LGTM boosts, so its score = mean(asym with left mask) - mean(asym with
    right mask) is large and positive. Returns channels sorted best first."""
    out = []
    for c in sorted({c for c, _ in asym}):
        left, right = asym.get((c, "left"), []), asym.get((c, "right"), [])
        if not left or not right:
            continue
        diffs = [a - b for a, b in zip(left, right)]
        mean = sum(diffs) / len(diffs)
        agree = sum(d > 0 for d in diffs) / len(diffs)
        out.append({"channel": c, "score": mean, "prompts_agreeing": agree, "n": len(diffs)})
    return sorted(out, key=lambda r: -r["score"])
