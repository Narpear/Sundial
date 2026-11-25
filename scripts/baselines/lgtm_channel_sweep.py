"""Which noise channel carries the light? The LGTM paper's channel analysis, run on any model.

    python scripts/baselines/lgtm_channel_sweep.py                   # 16 channels x 2 sides x 4 prompts = 128 images, ~10-15 min
    python scripts/baselines/lgtm_channel_sweep.py --model sdxl      # 4 channels: checks that channel 0 is the paper's "channel 1"

For every channel, LGTM boosts that channel on the left (then on the right) of the starting noise, on a
few prompts that name no direction, with the same seed. If a channel carries light, boosting it on the
left makes the image brighter on the left. Score per channel = (left-half minus right-half brightness
with the left mask) minus (the same with the right mask), averaged over prompts. Brightness is a quick
proxy for lighting, not the shadow reward: look at the images too.

Defaults: point light, radius 0.25, strength 1, seed 1000 (the mask of our LGTM runs on SD3.5). Writes runs/lgtm_sweep_<model>_s<strength>/:
images/, sweep.md (channels ranked), sweep.json. Refuses if it exists, unless --overwrite.
Then use the top channel: modal run sundial/baselines/modal_lgtm.py --step final --channels <top>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.baselines.lgtm import SHAPES, channel_scores  # noqa: E402

N_CHANNELS = {"sd35": 16, "sdxl": 4}
SIZES = {"sd35": 512, "sdxl": 1024}
GUIDANCE = {"sd35": 4.5, "sdxl": 7.5}


def sweep_jobs(rows: list[dict], n_channels: int, seed: int) -> list[dict]:
    return [{"prompt_id": r["id"], "prompt": r["prompt"], "seed": seed, "channel": c, "direction": d,
             "image_id": f"c{c:02d}_{d}_{r['id']}"}
            for c in range(n_channels) for d in ("left", "right") for r in rows]


def render(model: str, ranked: list[dict], settings: dict) -> str:
    L = [f"# LGTM channel sweep: {model}", "",
         f"{settings['n_prompts']} prompts with no direction, seed {settings['seed']}, {settings['steps']} steps, "
         f"mask {settings['shape']} radius {settings['radius']} strength {settings['strength']}.", "",
         "Score = how much brighter the boosted side gets (0-255 brightness scale). The light channel should "
         "stand out with a clearly positive score, agreed on by most prompts.", "",
         "| Rank | Channel (0-based) | Score | Prompts agreeing |", "| --- | --- | --- | --- |"]
    for k, r in enumerate(ranked, 1):
        L.append(f"| {k} | {r['channel']} | {r['score']:+.1f} | {r['prompts_agreeing']:.0%} of {r['n']} |")
    L += ["", f"Check the images in `images/` (c<channel>_<side>_<prompt>.png) before choosing."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(N_CHANNELS), default="sd35")
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20, help="fewer than a full run: enough to see brightness")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--shape", choices=SHAPES, default="point")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out")
    a = ap.parse_args()
    out = a.out or Path(f"runs/lgtm_sweep_{a.model}_s{a.strength:g}")

    rows = sorted((json.loads(l) for l in open("data/prompts/prompts.jsonl")
                   if json.loads(l).get("block") == "train_nodir_single"), key=lambda r: r["id"])[:a.n_prompts]
    jobs = sweep_jobs(rows, N_CHANNELS[a.model], a.seed)
    print(f"{len(jobs)} images ({N_CHANNELS[a.model]} channels x 2 sides x {len(rows)} prompts) -> {out}")
    if out.exists():
        if not a.overwrite:
            sys.exit(f"{out} exists: use another --out, or --overwrite to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    import torch
    from PIL import Image
    from sundial.generate import encode_prompts, generate, initial_noise, load_image_model, load_sdxl, pick_settings
    from sundial.baselines.lgtm import apply_lgtm, brightness_asymmetry
    s = pick_settings("fp16" if a.model == "sdxl" else "auto")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[s["dtype"]]
    size = SIZES[a.model]
    grid = (1, N_CHANNELS[a.model], size // 8, size // 8)

    def make_latents(j):
        return apply_lgtm(initial_noise(grid, j["seed"], dtype), j["direction"], j["channel"], a.radius, a.shape,
                          a.strength)

    if a.model == "sd35":
        embeddings = encode_prompts([r["prompt"] for r in rows], s["dtype"])
        pipe = load_image_model(s["dtype"])
    else:
        pipe = load_sdxl()
        embeddings = {r["prompt"]: {"prompt": r["prompt"]} for r in rows}
    generate(pipe, jobs, embeddings, out, steps=a.steps, guidance=GUIDANCE[a.model], size=size,
             meta={"sweep": True, **s}, make_latents=make_latents)

    asym = {}
    for j in jobs:
        img = Image.open(out / "images" / f"{j['image_id']}.png")
        asym.setdefault((j["channel"], j["direction"]), []).append(brightness_asymmetry(img))
    ranked = channel_scores(asym)
    settings = {"n_prompts": len(rows), "seed": a.seed, "steps": a.steps, "radius": a.radius, "shape": a.shape,
                "strength": a.strength}
    (out / "sweep.json").write_text(json.dumps({"settings": settings, "ranked": ranked}, indent=2))
    (out / "sweep.md").write_text(render(a.model, ranked, settings))
    print(render(a.model, ranked, settings))


if __name__ == "__main__":
    main()