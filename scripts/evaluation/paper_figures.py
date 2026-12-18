"""Qualitative figures for the final report: the same test prompt and seed side by side for several models.

Reads the evaluation bundle (sundial_eval.zip) directly; no GPU, no unpacking.

    python scripts/evaluation/paper_figures.py index        # per-image verdicts of every model -> runs/paper_figs/index.json
    python scripts/evaluation/paper_figures.py candidates   # contact sheets of candidate prompts, for picking by eye
    python scripts/evaluation/paper_figures.py figures      # the figures listed in FIGURES -> results/final_report/figures/

Verdicts are the paper's: SSISv2 correct / wrong at 0.3 object widths, VLM judge correct when the requested side
is the more probable one (r_VLM > 0). Frame colour in the figures = SSISv2 verdict.
"""
from __future__ import annotations

import csv
import io
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "sundial_eval.zip"
WORK = ROOT / "runs/paper_figs"
OUT = ROOT / "results/final_report/figures"
MODELS = {"untrained": "SD3.5-M", "rl_only_s300": "RL only", "sft_v2": "SFT", "sftrl_ssis_s300": "SUNDIAL"}
NODIR = {"untrained": "SD3.5-M", "sftrl_ssis_s300": "SUNDIAL"}
BLOCK = {"id_single": "ID, one object", "id_pairs": "ID, two objects", "new_object": "new object",
         "new_scene": "new scene", "new_source": "new light source", "new_wording": "new wording",
         "all_new": "all new", "ood_pairs": "two new objects", "id_nodir": "ID, no direction",
         "ood_nodir": "OOD, no direction"}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a0a0a0"
CLEAR = 0.3


def _z():
    return zipfile.ZipFile(ZIP)


def _jsonl(z, name):
    return [json.loads(l) for l in z.read(name).decode().splitlines() if l.strip()]


def index():
    """{key: {prompt, direction, block, seed, models: {model: {path, ssis, vlm}}}} for every directed test image,
    plus the no-direction images under key 'nodir:<id>'."""
    z = _z()
    prompts = {r["id"]: r for r in map(json.loads, (ROOT / "data/prompts/test.jsonl").open())}
    out = {}
    for sub, models in (("", MODELS), ("nodir/", NODIR)):
        for m in models:
            base = f"sundial_eval/test/{sub}{m}/"
            man = _jsonl(z, base + "manifest.jsonl")
            sc = {r["image_id"]: r for r in csv.DictReader(io.StringIO(z.read(base + "scores.csv").decode()))}
            vlm = {r["image_id"]: r for r in _jsonl(z, base + "vlm.jsonl")} if not sub else {}
            for r in man:
                pid, seed = r["id"].rsplit("-n", 1)
                key = f"{'nodir:' if sub else ''}{pid}:{seed}"
                meta = prompts[pid]
                row = out.setdefault(key, {"prompt": r["prompt"], "direction": r.get("direction"),
                                           "block": meta["block"], "seed": int(seed), "models": {}})
                off = sc[r["image_id"]]["offset"]
                if sub:
                    ssis = ("leans left" if off and float(off) <= -CLEAR else "leans right" if off and
                            float(off) >= CLEAR else "shadow" if off else "no shadow")
                    row["models"][m] = {"path": base + r["path"], "ssis": ssis, "offset": off}
                    row["models"][m]["ssis"] = {"shadow": "no clear side"}.get(ssis, ssis)
                    continue
                s = 1 if r["direction"] == "left" else -1   # light from the left -> shadow to the right (+x)
                ssis = ("no shadow" if not off else "correct" if s * float(off) >= CLEAR else
                        "wrong" if s * float(off) <= -CLEAR else "unclear")
                v = vlm.get(r["image_id"])
                vv = None
                if v:
                    rv = -s * v["light_score"]   # light_score = P(right) - P(left) (sundial/reward/vlm.py)
                    vv = "correct" if rv > 0 else "wrong" if rv < 0 else "unclear"
                row["models"][m] = {"path": base + r["path"], "ssis": ssis, "vlm": vv, "offset": off}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "index.json").write_text(json.dumps(out))
    print(f"{len(out)} images indexed -> {WORK / 'index.json'}")
    return out


def load_index():
    p = WORK / "index.json"
    return json.loads(p.read_text()) if p.exists() else index()


def _img(z, path, size):
    from PIL import Image
    return Image.open(io.BytesIO(z.read(path))).convert("RGB").resize((size, size), Image.LANCZOS)


def candidates():
    """Contact sheets (by eye): wins = SD3.5-M fails by both judges, SUNDIAL correct by both; one sheet per block.
    Plus failures (SUNDIAL wrong by SSIS) and no-direction prompts."""
    from PIL import Image, ImageDraw
    idx, z = load_index(), _z()
    sheets = WORK / "candidates"
    sheets.mkdir(parents=True, exist_ok=True)
    pick = {}
    for k, r in idx.items():
        if k.startswith("nodir:") or r["seed"] != 1000:
            continue
        u, s = r["models"]["untrained"], r["models"]["sftrl_ssis_s300"]
        if u["ssis"] != "correct" and u["vlm"] != "correct" and s["ssis"] == "correct" and s["vlm"] == "correct":
            pick.setdefault(r["block"], []).append(k)
    for block, keys in pick.items():
        keys = sorted(keys)[:24]
        W, T = 4 * 160, 160 + 14
        sheet = Image.new("RGB", (W * 2, T * ((len(keys) + 1) // 2)), "white")
        d = ImageDraw.Draw(sheet)
        for i, k in enumerate(keys):
            x0, y0 = (i % 2) * W, (i // 2) * T
            for j, m in enumerate(MODELS):
                sheet.paste(_img(z, idx[k]["models"][m]["path"], 156), (x0 + j * 160, y0))
            d.text((x0 + 2, y0 + 158), f"{i}:{k.split(':')[0][-9:]} {idx[k]['direction']}", fill="black")
        sheet.save(sheets / f"wins_{block}.jpg", quality=80)
        print(f"{block}: {len(pick[block])} wins; sheet of {len(keys)}")
    (WORK / "candidates.json").write_text(json.dumps({b: sorted(v)[:24] for b, v in pick.items()}, indent=1))


# ------------------------------------------------------------------------------------------------- figures
def _setup():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import rcParams
    rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"]})
    import matplotlib.pyplot as plt
    return plt


def _prompt(r, wrap):
    """The prompt wrapped to `wrap` characters, with the side word that is in the prompt set in bold (a
    shadow-worded prompt names the shadow's side, the opposite of the light's)."""
    import re
    import textwrap
    lines = textwrap.wrap(f"“{r['prompt']}”", wrap)
    return "\n".join(re.sub(r"\b(left|right)\b", r"$\\mathbf{\1}$", l) for l in lines)


def _frame(ax, colour, width):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(colour)
        s.set_linewidth(width)


def _colour(e, nodir=False):
    return GRAY if nodir else {"correct": BLUE, "wrong": ORANGE}.get(e["ssis"], GRAY)


def _save(fig, path, dpi):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01, dpi=dpi)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=dpi)
    print("wrote", path.with_suffix(".pdf"))


def strip_figure(keys, path, rows=("untrained", "sftrl_ssis_s300"), width=7.0, font=5.4, wrap=30, gap=0.03):
    """Main text: one column per prompt, one row per model, the prompt under each column. Fits a two-column
    page's full text width (figure*): `width` inches wide, about 0.37 x width tall for 7 prompts."""
    plt = _setup()
    idx, z = load_index(), _z()
    n, label = len(keys), 0.17
    cell = (width - label) / n
    lines = max(_prompt(idx[k], wrap).count("\n") + 1 for k in keys)
    cap = 0.03 + lines * font * 1.25 / 72
    H = len(rows) * cell + cap
    fig = plt.figure(figsize=(width, H))
    for c, k in enumerate(keys):
        r = idx[k]
        for i, m in enumerate(rows):
            ax = fig.add_axes([(label + c * cell + gap / 2) / width, (H - (i + 1) * cell + gap / 2) / H,
                               (cell - gap) / width, (cell - gap) / H])
            ax.imshow(_img(z, r["models"][m]["path"], 448))
            _frame(ax, _colour(r["models"][m]), 1.4)
            if c == 0:
                ax.set_ylabel(MODELS[m], fontsize=font + 1.4, labelpad=2)
        fig.text((label + (c + 0.5) * cell) / width, (cap - 0.02) / H, _prompt(r, wrap), ha="center", va="top",
                 fontsize=font, linespacing=1.15)
    _save(fig, path, 300)
    plt.close(fig)


def grid_figure(keys, path, models=tuple(MODELS), cell=1.3, font=6.4, wrap=32, nodir=False, gap=0.04):
    """Appendix: one row per prompt, one column per model, the prompt and its test block on the left."""
    plt = _setup()
    idx, z = load_index(), _z()
    labels = NODIR if nodir else MODELS
    text, head = 1.5, 0.2
    W, H = text + len(models) * cell, len(keys) * cell + head
    fig = plt.figure(figsize=(W, H))
    for j, m in enumerate(models):
        fig.text((text + (j + 0.5) * cell) / W, (H - 0.03) / H, labels[m], ha="center", va="top",
                 fontsize=font + 1.6, fontweight="bold")
    for i, k in enumerate(keys):
        r = idx[k]
        y = H - head - (i + 1) * cell
        for j, m in enumerate(models):
            e = r["models"][m]
            ax = fig.add_axes([(text + j * cell + gap / 2) / W, (y + gap / 2) / H, (cell - gap) / W, (cell - gap) / H])
            ax.imshow(_img(z, e["path"], 384))
            _frame(ax, _colour(e, nodir), 1.8)
            if nodir:
                ax.text(0.04, 0.04, e["ssis"], transform=ax.transAxes, fontsize=font - 0.8, color="white",
                        va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.6, lw=0))
        fig.text(0.02 / W, (y + cell / 2) / H, _prompt(r, wrap) + f"\n[{BLOCK.get(r['block'], r['block'])}]",
                 ha="left", va="center", fontsize=font, linespacing=1.2)
    _save(fig, path, 200)
    plt.close(fig)


def _directed(seed=1000):
    idx = load_index()
    return idx, sorted(k for k, r in idx.items() if not k.startswith("nodir:") and r["seed"] == seed)


def stratified(keys, n, rng):
    """n keys at random, cycling through the test blocks so every block appears."""
    idx = load_index()
    by = {}
    for k in keys:
        by.setdefault(idx[k]["block"], []).append(k)
    out, blocks = [], sorted(by)
    while len(out) < n and any(by.values()):
        for b in blocks:
            pool = [k for k in by[b] if k not in out]
            if pool and len(out) < n:
                out.append(rng.choice(pool))
    return out


def random_keys(n, seed=0):
    """Uncurated: directed test prompts at random (seed-1000 images), every block represented."""
    return stratified(_directed()[1], n, random.Random(seed))


def failure_keys(n, seed=0):
    """SUNDIAL's shadow on the wrong side by both judges, at random."""
    idx, keys = _directed()
    bad = [k for k in keys if idx[k]["models"]["sftrl_ssis_s300"]["ssis"] == "wrong"
           and idx[k]["models"]["sftrl_ssis_s300"]["vlm"] == "wrong"]
    print(f"failures by both judges (seed 1000): {len(bad)}")
    return stratified(bad, n, random.Random(seed))


def nodir_keys(n, seed=0):
    idx = load_index()
    keys = sorted(k for k, r in idx.items() if k.startswith("nodir:") and r["seed"] == 1000)
    return stratified(keys, n, random.Random(seed))


def _key(pid):
    return f"test-{pid}:1000"


SELECTION = {
    # main text: one per test block (two-object OOD in the appendix), SD3.5-M fails and SUNDIAL succeeds by both
    # judges; chosen by eye among those (runs/paper_figs/candidates/). Fig. 1's prompts are not reused.
    "main": ["id_single-0027", "id_pairs-0059", "new_object-0036", "new_scene-0028", "new_source-0003",
             "new_wording-0092", "all_new-0069"],
    # appendix, curated the same way: two per test block
    "curated": ["id_single-0049", "id_single-0001", "id_pairs-0017", "id_pairs-0052", "new_object-0012",
                "new_object-0061", "new_scene-0059", "new_scene-0044", "new_source-0009", "new_source-0071",
                "new_wording-0062", "new_wording-0076", "all_new-0007", "all_new-0017", "ood_pairs-0064",
                "ood_pairs-0001"],
}


def figures():
    OUT.mkdir(parents=True, exist_ok=True)
    strip_figure([_key(p) for p in SELECTION["main"]], OUT / "examples_main")
    cur = [_key(p) for p in SELECTION["curated"]]
    grid_figure(cur[:8], OUT / "examples_appendix_curated_1")
    grid_figure(cur[8:], OUT / "examples_appendix_curated_2")
    rnd = random_keys(16)
    grid_figure(rnd[:8], OUT / "examples_appendix_random_1")
    grid_figure(rnd[8:], OUT / "examples_appendix_random_2")
    grid_figure(failure_keys(8), OUT / "examples_appendix_failures")
    grid_figure(nodir_keys(8), OUT / "examples_appendix_nodir", models=tuple(NODIR), nodir=True)


if __name__ == "__main__":
    {"index": index, "candidates": candidates, "figures": figures}[sys.argv[1] if len(sys.argv) > 1 else "figures"]()
