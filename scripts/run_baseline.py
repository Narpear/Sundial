"""Untuned and LGTM baselines on a prompt file, for SD3.5-Medium or SDXL (needs the sundial-train env and
an NVIDIA GPU; 8 GB is enough for both).

    python scripts/run_baseline.py --model sdxl                          # 1. SDXL untuned  (1024, DDIM 50, cfg 7.5)
    python scripts/run_baseline.py --model sdxl --lgtm                   # 2. SDXL + LGTM   (channel 0 = paper's "channel 1")
    python scripts/run_baseline.py --model sd35 --lgtm --channel K       # 3. SD3.5 + LGTM  (512, 40 steps, cfg 4.5)
    python scripts/run_baseline.py --model sd35                          #    SD3.5 untuned (same images as generate_images.py)
    ... add --resume to finish an interrupted run; --limit 4 --out runs/trial for a quick look
    LGTM options: --shape line|point, --radius (fraction of width), --strength (1 = the paper),
                  --no-direction-text (plain prompt; direction only from the mask, as in the paper's Fig. 1-2)

Defaults per model: sd35 = our settings (512x512, 40 steps, guidance 4.5); sdxl = the LGTM paper's
(1024x1024, DDIM, 50 steps, guidance 7.5). Every run starts each image from the seed's noise, so an LGTM
image and its untuned twin differ only in the boosted channel. For SD3.5, pick --channel with
scripts/lgtm_channel_sweep.py first (see sundial/lgtm.py for why).

Images: <out>/images/<prompt id>_s<seed>.png; <out>/manifest.jsonl records prompt, direction and all
settings (including the LGTM ones). Default out: runs/test96_<model>[_lgtm]. Deletes <out> first unless --resume.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.generate import named_jobs  # noqa: E402
from sundial.lgtm import SHAPES  # noqa: E402

DEFAULTS = {"sd35": {"size": 512, "steps": 40, "guidance": 4.5},
            "sdxl": {"size": 1024, "steps": 50, "guidance": 7.5}}
NAMES = {"sd35": "SD3.5-Medium", "sdxl": "SDXL"}


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(DEFAULTS), required=True)
    ap.add_argument("--lgtm", action="store_true", help="apply LGTM to the starting noise")
    ap.add_argument("--channel", type=int, default=None,
                    help="noise channel LGTM boosts (0-based). sdxl default 0; sd35 must be chosen")
    ap.add_argument("--radius", type=float, default=0.5, help="LGTM mask radius, fraction of image width")
    ap.add_argument("--shape", choices=SHAPES, default="line", help="light source: line along the edge, or a point")
    ap.add_argument("--strength", type=float, default=1.0, help="LGTM: z * (1 + strength * mask); 1 = the paper")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (quick trial)")
    ap.add_argument("--no-direction-text", action="store_true",
                    help="remove the light phrase from each prompt (the paper gives LGTM the plain prompt; "
                         "the direction comes only from the mask)")
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts/flow_grpo/test_metadata.jsonl"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--t5-gpu-gb", type=float, default=4.5, help="sd35 only: share of T5 on the GPU in stage 1")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    for k, v in DEFAULTS[a.model].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.lgtm and a.channel is None:
        if a.model == "sdxl":
            a.channel = 0
        else:
            ap.error("--model sd35 --lgtm needs --channel (run scripts/lgtm_channel_sweep.py --model sd35 first)")
    a.out = a.out or Path(f"runs/test96_{a.model}{'_lgtm' if a.lgtm else ''}")
    return a


def main():
    a = parse()
    if not a.prompts.exists():
        sys.exit(f"{a.prompts} not found")
    rows = [json.loads(l) for l in a.prompts.open() if l.strip()][:a.limit]
    if a.no_direction_text:
        from sundial.lgtm import strip_direction_clause
        for r in rows:
            r["prompt_original"] = r["prompt"]
            r["prompt"] = strip_direction_clause(r["prompt"])
    jobs = named_jobs(rows, a.seeds, a.base_seed)
    if a.no_direction_text:
        for j, r in zip(jobs, [r for r in rows for _ in range(a.seeds)]):
            j["prompt_original"] = r["prompt_original"]
    label = NAMES[a.model] + (" + LGTM" if a.lgtm else " (untuned)")
    print(f"{label}: {len(jobs)} images, {a.size}x{a.size}, {a.steps} steps, guidance {a.guidance}"
          + (f", LGTM channel {a.channel}, {a.shape}, radius {a.radius}, strength {a.strength}" if a.lgtm else "")
          + f" -> {a.out}")

    if a.out.exists() and not a.resume:
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (a.out / "images" / f"{j['image_id']}.png").exists()]
    if not todo:
        print("all images already exist")
        return

    import torch
    from sundial.generate import encode_prompts, generate, load_image_model, pick_settings
    from sundial.lgtm import latents_maker, load_sdxl
    s = pick_settings("fp16" if a.model == "sdxl" else "auto")
    print(f"GPU: {s['gpu']} ({s['gpu_gb']} GB). Number type: {s['dtype']}.", flush=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[s["dtype"]]
    make_latents = latents_maker(a.model, a.size, dtype, a.lgtm, a.channel if a.lgtm else 0, a.radius, a.shape,
                                 a.strength)

    if a.model == "sd35":
        print(f"Stage 1/2: encoding {len({j['prompt'] for j in todo})} prompts ...", flush=True)
        embeddings = encode_prompts([j["prompt"] for j in todo], s["dtype"], t5_gpu_gb=a.t5_gpu_gb)
        print("Stage 2/2: loading the image model ...", flush=True)
        pipe = load_image_model(s["dtype"])
    else:
        print("Loading SDXL (parts move to the GPU only while in use) ...", flush=True)
        pipe = load_sdxl()
        embeddings = {j["prompt"]: {"prompt": j["prompt"]} for j in todo}

    meta = {"model": label, "prompts_file": str(a.prompts), "lgtm": a.lgtm,
            "direction_text_removed": a.no_direction_text, **s}
    if a.lgtm:
        meta.update({"lgtm_channel": a.channel, "lgtm_radius": a.radius, "lgtm_shape": a.shape,
                     "lgtm_strength": a.strength})
    generate(pipe, todo, embeddings, a.out, steps=a.steps, guidance=a.guidance, size=a.size,
             meta=meta, make_latents=make_latents)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()