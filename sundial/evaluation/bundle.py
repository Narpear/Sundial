"""Shared loader and statistics for the evaluation bundle (sundial_eval/), used by scripts/evaluation/eval_*.py.

A model is a folder <root>/<split>/<id>/ (prompts with a direction) plus <root>/<split>/nodir/<id>/ (without),
written by scripts/train/eval_val.py: manifest.jsonl, scores.csv (SSIS offset, PickScore), pairs.jsonl and,
after scripts/evaluation/vlm_judge_bundle.py, vlm.jsonl. Image keys are "<prompt id>-n<seed>".

Per-image measures (prompts with a direction):
  ssis_shift    SSIS shadow offset toward the requested side, clipped to [-1, 1] (no shadow = 0)
  ssis_correct  shadow at least 0.3 object widths on the requested side;  ssis_wrong: on the other side
  ssis_sideways shadow at least 0.3 object widths to either side;          ssis_found: SSIS found a shadow
  vlm_score     the VLM's light score toward the requested side (r_vlm in sundial/reward/vlm.py), in [-1, 1]
  vlm_correct   the VLM puts the light on the requested side (and sees a shadow); vlm_wrong: the other side
  vlm_found     the VLM says there is a cast shadow
  pickscore     raw PickScore
Prompts without a direction: ssis_found, vlm_found, pickscore, and the side the shadow leans to.

Subsets follow DATA.md: each block; ID = the in-distribution blocks; OOD = the out-of-distribution blocks;
light / shadow wording; one / two objects. Blocks have equal size, so pooled rates equal block averages.
Paired tests are over prompts (each prompt's seeds averaged), two-sided sign-flip; intervals are 95% bootstrap.
"""
from __future__ import annotations

import csv
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

CLEAR = 0.3
ID_BLOCKS = ("id_single", "id_pairs")
OOD_BLOCKS = ("new_object", "new_scene", "new_source", "new_wording", "all_new", "ood_pairs")
NODIR_BLOCKS = {"ID": ("id_nodir",), "OOD": ("ood_nodir",)}
REPO = Path(__file__).resolve().parents[2]
PROMPTS = {"test": REPO / "data/prompts/test.jsonl", "val": REPO / "data/prompts/flow_grpo/test_metadata.jsonl"}


def prompt_of(key: str) -> str:
    return key.rsplit("-n", 1)[0]


def _clip(x):
    return max(-1.0, min(1.0, x))


def load_meta(split: str) -> dict:
    return {r["id"]: r for r in map(json.loads, PROMPTS[split].open())}


def _read_folder(folder: Path) -> dict:
    """image key -> {direction, prompt, path, image_id, offset, pickscore, vlm}"""
    if not (folder / "scores.csv").exists():
        return {}
    man = {m["image_id"]: m for m in map(json.loads, (folder / "manifest.jsonl").open())}
    vlm = {}
    if (folder / "vlm.jsonl").exists():
        vlm = {r["image_id"]: r for r in map(json.loads, (folder / "vlm.jsonl").open())}
    out = {}
    for r in csv.DictReader((folder / "scores.csv").open()):
        m = man[r["image_id"]]
        out[m["id"]] = {"image_id": r["image_id"], "direction": m.get("direction"), "prompt": m["prompt"],
                        "path": folder / m["path"],
                        "offset": None if r.get("offset", "") == "" else float(r["offset"]),
                        "pickscore": float(r["pickscore"]) if r.get("pickscore") else None,
                        "vlm": vlm.get(r["image_id"])}
    return out


def measures(r: dict) -> dict:
    """Per-image measures for a prompt with a direction (see module docstring)."""
    sign = 1 if r["direction"] == "left" else -1          # light from the left -> shadow to the right (+)
    o = r["offset"]
    s = None if o is None else _clip(sign * o)
    m = {"ssis_found": float(o is not None), "ssis_shift": 0.0 if s is None else s,
         "ssis_correct": float(s is not None and s >= CLEAR), "ssis_wrong": float(s is not None and s <= -CLEAR),
         "ssis_sideways": float(s is not None and abs(s) >= CLEAR), "pickscore": r["pickscore"]}
    v = r.get("vlm")
    if v is not None:
        score = v["light_score"] if r["direction"] == "right" else -v["light_score"]
        found = bool(v["shadow_found"])
        m.update(vlm_score=score, vlm_found=float(found), vlm_correct=float(found and score > 0),
                 vlm_wrong=float(found and score < 0))
    return m


def nodir_measures(r: dict) -> dict:
    o = r["offset"]
    m = {"ssis_found": float(o is not None), "pickscore": r["pickscore"],
         "lean_left": float(o is not None and o <= -CLEAR), "lean_right": float(o is not None and o >= CLEAR)}
    if r.get("vlm") is not None:
        m["vlm_found"] = float(bool(r["vlm"]["shadow_found"]))
    return m


class Model:
    def __init__(self, root: Path, split: str, mid: str, label: str | None = None):
        self.id, self.label = mid, label or mid
        self.folder = root / split / mid
        self.nodir_folder = root / split / "nodir" / mid
        self.d = _read_folder(self.folder)
        self.nd = _read_folder(self.nodir_folder)
        self.m = {k: measures(r) for k, r in self.d.items()}
        self.nm = {k: nodir_measures(r) for k, r in self.nd.items()}

    def ok(self) -> bool:
        return bool(self.d)

    def has(self, metric: str) -> bool:
        return any(metric in v and v[metric] is not None for v in self.m.values())


# ------------------------------------------------------------------------------------------ subsets
def subsets(meta: dict, keys) -> dict:
    """name -> set of image keys (prompts with a direction), in reporting order."""
    def where(f):
        return {k for k in keys if prompt_of(k) in meta and f(meta[prompt_of(k)])}
    out = {"Overall": set(keys), "ID": where(lambda m: m["block"] in ID_BLOCKS),
           "OOD": where(lambda m: m["block"] in OOD_BLOCKS)}
    for b in ID_BLOCKS + OOD_BLOCKS:
        out[b] = where(lambda m, b=b: m["block"] == b)
    out["light wording"] = where(lambda m: m.get("phrasing") == "light")
    out["shadow wording"] = where(lambda m: m.get("phrasing") == "shadow")
    out["one object"] = where(lambda m: m.get("n_objects") == 1)
    out["two objects"] = where(lambda m: m.get("n_objects") == 2)
    return {k: v for k, v in out.items() if v}


def nodir_subsets(meta: dict, keys) -> dict:
    out = {"Overall": set(keys)}
    for name, blocks in NODIR_BLOCKS.items():
        out[name] = {k for k in keys if meta.get(prompt_of(k), {}).get("block") in blocks}
    return {k: v for k, v in out.items() if v}


# ------------------------------------------------------------------------------------------ statistics
def rate(model: Model, metric: str, keys, nodir: bool = False):
    src = model.nm if nodir else model.m
    vals = [src[k][metric] for k in keys if k in src and src[k].get(metric) is not None]
    return st.mean(vals) if vals else None


def per_prompt(model: Model, metric: str, keys, nodir: bool = False) -> dict:
    src = model.nm if nodir else model.m
    g = defaultdict(list)
    for k in keys:
        v = src.get(k, {}).get(metric)
        if v is not None:
            g[prompt_of(k)].append(v)
    return {p: st.mean(v) for p, v in g.items()}


def sign_flip(diffs, reps=20000, seed=0) -> float:
    """Two-sided paired sign-flip (permutation) test of mean(diffs) = 0."""
    try:
        import numpy as np
    except ImportError:          # slow pure-Python fallback
        rng = random.Random(seed)
        obs = abs(st.mean(diffs))
        hits = sum(abs(st.mean([x * rng.choice((1, -1)) for x in diffs])) >= obs for _ in range(reps))
        return (hits + 1) / (reps + 1)
    d = np.asarray(diffs, dtype=float)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, reps, 2000):
        n = min(2000, reps - start)
        signs = rng.choice((-1.0, 1.0), size=(n, d.size))
        hits += int((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum())
    return (hits + 1) / (reps + 1)


def bootstrap(diffs, reps=2000, seed=0):
    """95% bootstrap interval of mean(diffs), resampling prompts."""
    try:
        import numpy as np
    except ImportError:
        rng = random.Random(seed)
        ms = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(reps))
        return ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]
    d = np.asarray(diffs, dtype=float)
    idx = np.random.default_rng(seed).integers(0, d.size, size=(reps, d.size))
    ms = d[idx].mean(axis=1)
    return float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def holm(ps: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error over the list)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def paired(a: Model, b: Model, metric: str, keys, reps=20000, nodir=False) -> dict | None:
    """b - a over prompts present in both (seeds averaged per prompt)."""
    A, B = per_prompt(a, metric, keys, nodir), per_prompt(b, metric, keys, nodir)
    ks = sorted(set(A) & set(B))
    if len(ks) < 10:
        return None
    d = [B[k] - A[k] for k in ks]
    lo, hi = bootstrap(d)
    return {"diff": st.mean(d), "lo": lo, "hi": hi, "p": sign_flip(d, reps), "prompts": len(ks),
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}


# ------------------------------------------------------------------------------------------ config
def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    root = Path(cfg["root"])
    cfg["root"] = root if root.is_absolute() else REPO / root
    cfg["out"] = REPO / cfg.get("out", "results/final_report")
    return cfg


def load_models(cfg: dict, split: str = "test", quiet: bool = False) -> list[Model]:
    ms = [Model(cfg["root"], split, s["id"], s.get("label")) for s in cfg["models"]]
    missing = [m.id for m in ms if not m.ok()]
    if missing and not quiet:
        print(f"(no {split} results yet, skipped: {', '.join(missing)})")
    return [m for m in ms if m.ok()]


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"
