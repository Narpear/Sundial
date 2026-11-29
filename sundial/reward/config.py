"""Every setting of the reward in one place. Standard library only.

    R = alpha * R_dir + beta * R_cons + gamma * R_pref
    no trusted pair (the gate):  R = NO_SHADOW (-1) + gamma * R_pref

`RewardConfig()` is the current reward; `RewardConfig.legacy()` reproduces the earlier R_cons and R_pref
(see consistency.py and preference.py) so older results can be re-scored.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

from sundial.reward.pairs import MIN_SCORE

CONS_MODES = ("legacy", "v2", "v3")


@dataclass(frozen=True)
class RewardConfig:
    alpha: float = 0.8            # R_dir weight; < 1 so a wrong-side shadow (-alpha) beats no shadow (-1)
    beta: float = 0.5             # R_cons weight
    gamma: float = 0.1            # R_pref weight
    min_score: float = MIN_SCORE  # SSIS confidence a pair needs (object and shadow)
    cons_mode: str = "v3"         # "v3": v2 on 2-object prompts with 2+ pairs, else 1, added as a penalty
                                  # "v2": 0 with < 2 pairs, tolerant of tiny offsets; "legacy": |sum a d| / sum a|d|
    cons_eps_frac: float = 0.05   # v2: eps = cons_eps_frac * total shadow area
    pref_clip_low: float = -3.0   # R_pref = clip(z, low, high): a large penalty for a much worse image ...
    pref_clip_high: float = 0.5   # ... and only a small gain for a better one
    warn: bool = True

    def __post_init__(self):
        if self.cons_mode not in CONS_MODES:
            raise ValueError(f"cons_mode must be one of {CONS_MODES}, got {self.cons_mode!r}")
        if not self.pref_clip_low < 0 < self.pref_clip_high:
            raise ValueError("need pref_clip_low < 0 < pref_clip_high")
        if self.warn and self.alpha >= 1:
            warnings.warn(f"alpha = {self.alpha} >= 1: a single shadow on the WRONG side scores -alpha <= -1, i.e. no "
                          "better than drawing no shadow at all (the gate, -1). Use alpha < 1 to keep wrong > none.",
                          stacklevel=3)

    @classmethod
    def legacy(cls, **kw) -> "RewardConfig":
        """The earlier R_cons formula and R_pref clipped to [-1, 1]."""
        return cls(**{"cons_mode": "legacy", "pref_clip_low": -1.0, "pref_clip_high": 1.0, **kw})


def expected_ordering(cfg: RewardConfig) -> dict[str, float]:
    """Reward of a single-object prompt with a side, at R_pref = 0 (one pair: R_cons = 0 in v2, 1 in legacy;
    v3 adds no R_cons term here).

    Must be strictly decreasing: correct > soft (no clear side) > wrong > none."""
    cons1 = {"legacy": 1.0, "v2": 0.0, "v3": 0.0}[cfg.cons_mode]   # what the R_cons term adds for one pair
    order = {"correct": cfg.alpha * 1 + cfg.beta * cons1, "soft": cfg.alpha * 0 + cfg.beta * cons1,
             "wrong": cfg.alpha * -1 + cfg.beta * cons1, "none": -1.0}
    return order


def check_ordering(cfg: RewardConfig) -> tuple[bool, str]:
    o = expected_ordering(cfg)
    vals = list(o.values())
    ok = all(a > b for a, b in zip(vals, vals[1:]))
    text = " > ".join(f"{k} {v:+.2f}" for k, v in o.items())
    return ok, ("OK   " if ok else "BAD  ") + text
