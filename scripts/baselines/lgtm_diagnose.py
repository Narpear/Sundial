"""Find out what causes LGTM's blob artifacts, by changing one thing at a time (SDXL, sundial-train env).

    python scripts/baselines/lgtm_diagnose.py                      # 4 validation prompts x 4 variants = 16 images, ~8 min

For each of the first N prompts with a direction, with the paper's settings (SDXL, DDIM,
50 steps, guidance 7.5, 1024) and the same seed, it makes:
    A  untuned, prompt as written ("..., light coming from the right")
    B  LGTM,    prompt as written                       <- what gave blobs
    C  untuned, light phrase removed ("a photo of a bear on a sandy beach")
    D  LGTM,    light phrase removed                    <- what the paper's Fig. 1-2 do
Blob score = share of almost pure black/white pixels on the lit side, minus the same for the untuned twin
(B - A, D - C). Near 0 = no blobs. If B has blobs and D does not, the light phrase is the cause.

Writes runs/lgtm_diagnose/: images/, diagnose.md, diagnose.json. Refuses if it exists, unless --overwrite.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.baselines.lgtm import SHAPES, strip_direction_clause  # noqa: E402

VARIANTS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}  # (lgtm, strip text)


def diagnose_jobs(rows: list[dict], seed: int) -> list[dict]:
    jobs = []
    for r in rows:
        for v, (lgtm, strip) in VARIANTS.items():
            jobs.append({"prompt_id": r["id"], "variant": v, "lgtm": lgtm, "seed": seed, "direction": r["direction"],
                         "prompt": strip_direction_clause(r["prompt"]) if strip else r["prompt"],
                         "image_id": f"{v}_{r['id']}"})
    return jobs


def summarize(scores: dict[tuple[str, str], float]) -> dict:
    """scores[(prompt_id, variant)] = saturated share on the lit side -> per-prompt blob scores."""
    out = {}
    for pid in sorted({p for p, _ in scores}):
        out[pid] = {"with_light_phrase": scores[(pid, "B")] - scores[(pid, "A")],
                    "without_light_phrase": scores[(pid, "D")] - scores[(pid, "C")]}
    return out


def render(summary: dict, rows: dict, settings: dict) -> str:
    L = ["# LGTM blob diagnosis (SDXL)", "",
         f"Settings: {settings}", "",
         "Blob score = extra share of almost pure black/white pixels on the lit side, LGTM minus its untuned twin "
         "(same seed, same prompt). 0% = no blobs.", "",
         "| Prompt | Lit side | With light phrase (B - A) | Without light phrase (D - C) |", "| --- | --- | --- | --- |"]
    for pid, v in summary.items():
        L.append(f"| {rows[pid]['prompt']} | {rows[pid]['direction']} | {v['with_light_phrase']:+.1%} | "
                 f"{v['without_light_phrase']:+.1%} |")
    L += ["", "Look at the images too: images/<variant>_<prompt id>.png (A/C untuned, B/D LGTM)."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts/val.jsonl"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--shape", choices=SHAPES, default="point")
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=Path("runs/lgtm_diagnose"))
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out")
    a = ap.parse_args()

    rows = [json.loads(l) for l in a.prompts.open() if l.strip()]
    rows = [r for r in rows if r.get("direction")][:a.n]
    jobs = diagnose_jobs(rows, a.seed)
    print(f"{len(jobs)} images -> {a.out}")
    if a.out.exists():
        if not a.overwrite:
            sys.exit(f"{a.out} exists: use another --out, or --overwrite to replace it")
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)

    import torch
    from PIL import Image
    from sundial.generate import generate, initial_noise, load_sdxl, pick_settings
    from sundial.baselines.lgtm import apply_lgtm, saturated_fraction
    s = pick_settings("fp16")
    grid = (1, 4, 128, 128)

    def make_latents(j):
        z = initial_noise(grid, j["seed"], torch.float16)
        return apply_lgtm(z, j["direction"], a.channel, a.radius, a.shape, a.strength) if j["lgtm"] else z

    pipe = load_sdxl()
    embeddings = {j["prompt"]: {"prompt": j["prompt"]} for j in jobs}
    generate(pipe, jobs, embeddings, a.out, steps=a.steps, guidance=a.guidance, size=1024,
             meta={"diagnose": True, **s}, make_latents=make_latents)

    scores = {(j["prompt_id"], j["variant"]): saturated_fraction(Image.open(a.out / "images" / f"{j['image_id']}.png"),
                                                                 j["direction"]) for j in jobs}
    summary = summarize(scores)
    settings = {"steps": a.steps, "guidance": a.guidance, "channel": a.channel, "strength": a.strength,
                "shape": a.shape, "radius": a.radius, "seed": a.seed}
    by_id = {r["id"]: r for r in rows}
    (a.out / "diagnose.json").write_text(json.dumps({"settings": settings, "summary": summary,
                                                     "raw": {f"{p}|{v}": x for (p, v), x in scores.items()}}, indent=2))
    (a.out / "diagnose.md").write_text(render(summary, by_id, settings))
    print(render(summary, by_id, settings))


if __name__ == "__main__":
    main()