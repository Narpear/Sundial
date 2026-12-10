"""How strongly each reward term actually pulls in Flow-GRPO, to choose gamma. Changes nothing.

    python scripts/evaluation/reward_spread.py --run test_sd35 --pickscore runs/pickscore/test_sd35.jsonl

GRPO normalizes rewards within each group (one prompt, G images), so a term's effective weight is its spread
WITHIN a group, not its coefficient. For base-model images grouped by prompt this prints, per term
(alpha*R_dir with the gate, beta*R_cons, gamma*R_pref, total): the mean within-group std, the ratio
std(gamma*R_pref) / std(alpha*R_dir), and the share of images that hit the gate per prompt type.

R_pref needs raw PickScores (scripts/evaluation/pickscore_norm.py --no-norm --out ...) and a norm. Without
data/reward/pickscore_norm.json the norm is fitted on these same images, both ways (sd pooled within prompts,
and overall sd), and both are reported: the choice changes gamma's effective weight a lot.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.reward.combine import reward  # noqa: E402
from sundial.reward.config import RewardConfig, check_ordering  # noqa: E402
from sundial.reward.preference import NORM_PATH, fit_norm, load_norm  # noqa: E402

TYPES = ("single-object, side", "two-object, side", "no direction")


def prompt_type(m: dict) -> str:
    if m.get("direction") is None:
        return "no direction"
    return "two-object, side" if len(m.get("objects") or []) >= 2 else "single-object, side"


def std(xs):  # population std, as GRPO's group normalization
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def spread(rows, groups, cfg, norm):
    """Per type and overall: mean within-group std of each weighted term, and the gate share."""
    terms = ("dir", "cons", "pref", "total")
    by_type = defaultdict(lambda: {t: [] for t in terms})
    gate = defaultdict(lambda: [0, 0])
    for pid, idx in groups.items():
        vals = {t: [] for t in terms}
        for i in idx:
            r = rows[i]
            out = reward(r["pairs"], r["direction"], r.get("pickscore"), norm, cfg)
            for t in ("dir", "cons", "pref"):
                vals[t].append(out["terms"][t])
            vals["total"].append(out["reward"])
            g = gate[r["type"]]
            g[0] += not out["shadow_found"]
            g[1] += 1
        for t in terms:
            by_type[rows[idx[0]]["type"]][t].append(std(vals[t]))
            by_type["all"][t].append(std(vals[t]))
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {k: {t: mean(v[t]) for t in terms} | {"n_groups": len(v["dir"])} for k, v in by_type.items()}, gate


def main():
    d = RewardConfig(warn=False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="test_sd35", help="results/<run>/ with manifest.jsonl and pairs.jsonl")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--pickscore", type=Path, default=None, help="raw PickScores, one json line per image")
    ap.add_argument("--norm", type=Path, default=NORM_PATH)
    ap.add_argument("--alpha", type=float, default=d.alpha)
    ap.add_argument("--beta", type=float, default=d.beta)
    ap.add_argument("--gamma", type=float, default=d.gamma)
    args = ap.parse_args()
    cfg = RewardConfig(alpha=args.alpha, beta=args.beta, gamma=args.gamma)
    print("ordering, single-object prompt with a side:", check_ordering(cfg)[1])

    man = {m["image_id"]: m for m in read_jsonl(args.results / args.run / "manifest.jsonl")}
    pairs = {r["image_id"]: r["pairs"] for r in read_jsonl(args.results / args.run / "pairs.jsonl") if not r["flipped"]}
    ps = {r["image_id"]: r["pickscore"] for r in read_jsonl(args.pickscore)} if args.pickscore else {}
    rows = [{"image_id": i, "pairs": pairs[i], "direction": m.get("direction"), "type": prompt_type(m),
             "prompt_id": m["prompt_id"], "pickscore": ps.get(i)} for i, m in man.items() if i in pairs]
    if ps and any(r["pickscore"] is None for r in rows):
        raise SystemExit("some images have no PickScore")
    groups = defaultdict(list)
    for k, r in enumerate(rows):
        groups[r["prompt_id"]].append(k)
    groups = {p: ix for p, ix in groups.items() if len(ix) >= 2}
    sizes = sorted({len(ix) for ix in groups.values()})
    print(f"{args.run}: {len(rows)} images, {len(groups)} prompts with 2+ images (group sizes {sizes}); "
          f"weights alpha {cfg.alpha}, beta {cfg.beta}, gamma {cfg.gamma}; R_cons {cfg.cons_mode}; "
          f"R_pref clip [{cfg.pref_clip_low}, {cfg.pref_clip_high}]\n")

    norms = {}
    if ps:
        if args.norm.exists():
            norms["saved norm"] = load_norm(args.norm)
        else:
            by_prompt = defaultdict(list)
            for r in rows:
                by_prompt[r["prompt_id"]].append(r["pickscore"])
            within = fit_norm(by_prompt)
            overall = fit_norm({str(k): [r["pickscore"]] for k, r in enumerate(rows)})
            norms[f"sd within prompts ({within['sd']:.3f}), fitted on these images"] = within
            norms[f"sd overall ({overall['sd']:.3f}), fitted on these images"] = overall
    else:
        norms["no PickScores: R_pref = 0"] = None

    for name, norm in norms.items():
        S, gate = spread(rows, groups, cfg, norm)
        print(f"### R_pref norm: {name}")
        print("| prompts | groups | std alpha*R_dir (+gate) | std beta*R_cons | std gamma*R_pref | std total "
              "| gamma*R_pref / alpha*R_dir |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for k in ("all",) + TYPES:
            if k not in S:
                continue
            s = S[k]
            ratio = s["pref"] / s["dir"] if s["dir"] else float("nan")
            print(f"| {k} | {s['n_groups']} | {s['dir']:.3f} | {s['cons']:.3f} | {s['pref']:.3f} | {s['total']:.3f} "
                  f"| {ratio:.2f} |")
        print()
    print("| prompts | images | hit the gate (no trusted pair) |")
    print("| --- | --- | --- |")
    for k in TYPES:
        if k in gate:
            print(f"| {k} | {gate[k][1]} | {gate[k][0] / gate[k][1]:.0%} |")


if __name__ == "__main__":
    main()
