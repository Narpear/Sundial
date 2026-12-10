"""Image figures for the paper / poster: the same prompt and seed side by side for several models.

    python scripts/evaluation/eval_visuals.py --config scripts/evaluation/final_eval.json

Config key "examples": {"models": [ids], "random_pages": 2, "per_page": 6, "seed": 0, "teaser": 4}
Writes <out>/visuals/ (each figure as PDF for the paper and JPEG for slides):
  teaser          a few prompts where the last model gets the side right and the first one gets it wrong, chosen
                  only among prompts where both judges (SSIS and, when scored, the VLM) agree -- a highlight figure
  random_<n>      prompts drawn at random (fixed seed): the honest picture, use next to the teaser
  fixed / broke   prompts the last model fixed / broke relative to the first (SSIS), at random among those
  nodir           prompts without a direction (there should be a shadow, on any side)
Frame colour = SSIS verdict (blue correct side, orange wrong side, gray no clear side or no shadow); the caption
under each image adds the VLM's verdict once scripts/evaluation/vlm_judge_bundle.py has run.
"""
from __future__ import annotations

import argparse
import random
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.evaluation import bundle as B  # noqa: E402

BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#9a9a9a", "#222222"


def verdict(m: B.Model, k: str):
    x = m.m[k]
    ssis = "correct side" if x["ssis_correct"] else "wrong side" if x["ssis_wrong"] else \
        "no shadow" if not x["ssis_found"] else "no clear side"
    vlm = None
    if "vlm_correct" in x:
        vlm = "correct" if x["vlm_correct"] else "wrong" if x["vlm_wrong"] else "no shadow"
    return ssis, vlm


def grid(path: Path, models, keys, title: str, nodir: bool = False, cell: float = 2.3):
    """rows = prompts, columns = models."""
    fig, axes = plt.subplots(len(keys), len(models), figsize=(cell * len(models) + 2.3, (cell + 0.35) * len(keys)),
                             squeeze=False)
    for r, k in enumerate(keys):
        for c, m in enumerate(models):
            ax = axes[r][c]
            d = (m.nd if nodir else m.d)[k]
            ax.imshow(Image.open(d["path"]).convert("RGB").resize((256, 256)))
            ax.set_xticks([])
            ax.set_yticks([])
            if nodir:
                col, cap = GRAY, ("shadow found" if m.nm[k]["ssis_found"] else "no shadow found")
            else:
                ssis, vlm = verdict(m, k)
                col = {"correct side": BLUE, "wrong side": ORANGE}.get(ssis, GRAY)
                cap = f"SSIS: {ssis}" + (f"\nVLM: {vlm}" if vlm else "")
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(3.5)
            ax.set_xlabel(cap, fontsize=8, color=col if col != GRAY else "#555555", labelpad=3)
            if r == 0:
                ax.set_title(textwrap.fill(m.label, 20), fontsize=9.5, fontweight="bold")
        d = (models[0].nd if nodir else models[0].d)[k]
        want = "" if nodir else ("\n\nlight from the LEFT:\nshadow should fall RIGHT" if d["direction"] == "left"
                                 else "\n\nlight from the RIGHT:\nshadow should fall LEFT")
        axes[r][0].text(-0.08, 0.5, textwrap.fill(d["prompt"], 28) + want, transform=axes[r][0].transAxes,
                        ha="right", va="center", fontsize=8, color=INK)
    h = (cell + 0.35) * len(keys)
    title = textwrap.fill(title, int(11 * (cell * len(models) + 2.3)))
    top = 0.45 + 0.17 * title.count("\n")
    fig.suptitle(title, x=0.01, y=1 - 0.08 / h, ha="left", va="top", fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=2.1 / (cell * len(models) + 2.3), right=0.995, top=1 - (top + 0.3) / h, bottom=0.02,
                        wspace=0.06, hspace=0.42)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".jpg"), dpi=110, pil_kwargs={"quality": 88})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("scripts/evaluation/final_eval.json"))
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    cfg = B.load_config(a.config)
    ex = cfg.get("examples", {})
    all_models = {m.id: m for m in B.load_models(cfg, a.split, quiet=True)}
    models = [all_models[i] for i in ex.get("models", list(all_models)) if i in all_models]
    out = cfg["out"] / "visuals"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(ex.get("seed", 0))
    per = ex.get("per_page", 6)
    keys = sorted(set.intersection(*(set(m.d) for m in models)))
    first, last = models[0], models[-1]
    note = ("Same prompt and seed in every column. Frame = SSIS verdict: blue correct side, orange wrong side, "
            "gray no clear side / no shadow.")

    # teaser: last right & first wrong, by SSIS and (when available) by the VLM too; one prompt per seed pair
    both_vlm = all("vlm_correct" in m.m[keys[0]] for m in (first, last))
    cand = [k for k in keys if last.m[k]["ssis_correct"] and first.m[k]["ssis_wrong"]
            and (not both_vlm or (last.m[k]["vlm_correct"] and first.m[k]["vlm_wrong"]))]
    seen, teaser = set(), []
    for k in rng.sample(cand, len(cand)):
        if B.prompt_of(k) not in seen:
            seen.add(B.prompt_of(k))
            teaser.append(k)
    teaser = teaser[:ex.get("teaser", 4)]
    if teaser:
        grid(out / "teaser", models, teaser,
             f"Highlights: {last.label} on the correct side where {first.label} was on the wrong one "
             f"({len(cand)} such images of {len(keys)}; " + ("both judges agree" if both_vlm else "SSIS") +
             "). See the random pages for typical results.")

    for p in range(ex.get("random_pages", 2)):
        sample = rng.sample(keys, per)
        grid(out / f"random_{p + 1}", models, sample, f"Random test prompts, page {p + 1}. {note}")

    fixed = [k for k in keys if first.m[k]["ssis_wrong"] and last.m[k]["ssis_correct"]]
    broke = [k for k in keys if first.m[k]["ssis_correct"] and last.m[k]["ssis_wrong"]]
    if fixed:
        grid(out / "fixed", models, rng.sample(fixed, min(per, len(fixed))),
             f"Fixed: {first.label} wrong side, {last.label} correct side ({len(fixed)} images). {note}")
    if broke:
        grid(out / "broke", models, rng.sample(broke, min(per, len(broke))),
             f"Broken: {first.label} correct side, {last.label} wrong side ({len(broke)} images). {note}")

    nd_models = [m for m in models if m.nd]
    if nd_models:
        nkeys = sorted(set.intersection(*(set(m.nd) for m in nd_models)))
        grid(out / "nodir", nd_models, rng.sample(nkeys, min(per, len(nkeys))),
             "Prompts without a direction (a shadow is expected, on either side). Same prompt and seed per row.",
             nodir=True)
    print(f"visuals -> {out}: " + ", ".join(sorted(p.stem for p in out.glob("*.jpg"))))


if __name__ == "__main__":
    main()
