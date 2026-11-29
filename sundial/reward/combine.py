"""The one number training uses. Standard library only (R_pref arrives as a number).

    shadow found:      R = alpha * R_dir + beta * R_cons + gamma * R_pref
                       (cons_mode v3: beta * (R_cons - 1), a penalty for conflicting shadows only)
    no trusted pair:   R = NO_SHADOW (-1) + gamma * R_pref          (the gate)

    R_dir    direction.py    prompt asks for a side: in [-1, 1]; asks for none: 0
    R_cons   consistency.py  in [0, 1]; mode and eps in RewardConfig
    R_pref   preference.py   clip(z, low, high); left out (0) when not computed

Each term is computed by its own module; this one applies the gate and the weights (config.py), so a term
can be changed, switched off (weight 0) or checked on its own.
"""
from __future__ import annotations

from dataclasses import asdict

from sundial.reward.config import RewardConfig
from sundial.reward.consistency import r_cons as consistency
from sundial.reward.direction import NO_SHADOW, direction_reward, shadow_offset
from sundial.reward.preference import r_pref as standardize

DEFAULT = RewardConfig(warn=False)  # module-level default; a config the caller builds still warns


def combine(shadow_found: bool, r_dir: float | None, r_cons: float, r_pref: float | None,
            cfg: RewardConfig = DEFAULT) -> dict:
    """Apply the gate and the weights to already-computed terms (r_dir None: the prompt asks for no side;
    r_pref None: not computed). Returns the total and each weighted term, for logging."""
    pref = 0.0 if r_pref is None else cfg.gamma * r_pref
    if not shadow_found:
        terms = {"dir": NO_SHADOW, "cons": 0.0, "pref": pref}
    else:
        cons = cfg.beta * (r_cons - 1.0) if cfg.cons_mode == "v3" else cfg.beta * r_cons
        terms = {"dir": cfg.alpha * (0.0 if r_dir is None else r_dir), "cons": cons, "pref": pref}
    return {"reward": sum(terms.values()), "terms": terms, "config": asdict(cfg)}


def reward(pairs: list[dict], direction: str | None, pickscore: float | None = None, norm: dict | None = None,
           cfg: RewardConfig = DEFAULT, mirror_pairs: list[dict] | None = None, width: int | None = None,
           n_objects: int | None = None) -> dict:
    """The full reward for one image: SSIS pairs, the prompt's side, and (optionally) its raw PickScore + norm.
    mirror_pairs + width (SSIS on the left-right mirrored image): the mirror retry of direction.py, used only
    when `pairs` has no trusted pair; R_cons then reads the mirrored pairs (it does not depend on the side).
    n_objects: objects the prompt asks for (cons_mode v3 applies R_cons only with 2+).

    Returns combine()'s output plus each raw term: {"reward", "terms", "config", "r_dir", "r_cons", "r_pref",
    "shadow_found"}."""
    d = direction_reward(pairs, direction, cfg.min_score, mirror_pairs=mirror_pairs, width=width)
    own = shadow_offset(pairs, cfg.min_score) is not None
    c = consistency(pairs if own or mirror_pairs is None else mirror_pairs, cfg.cons_mode, cfg.min_score,
                    cfg.cons_eps_frac, n_objects)
    p = None if pickscore is None else standardize(pickscore, norm, cfg.pref_clip_low, cfg.pref_clip_high)
    out = combine(d["shadow_found"], d["r_dir"], c, p, cfg)
    return {**out, "r_dir": d["r_dir"], "r_cons": c, "r_pref": p, "shadow_found": d["shadow_found"]}
