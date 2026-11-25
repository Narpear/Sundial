"""Untuned baselines on a prompt file, for SD3.5-Medium or SDXL (needs the sundial-train env and an
NVIDIA GPU; 8 GB is enough for both). LGTM is separate: sundial/baselines/modal_lgtm.py, modal_lgtm_sdxl.py.

    python scripts/baselines/run_untuned.py                                     # SD3.5 on the test prompts, 2 seeds -> runs/test_sd35
    python scripts/baselines/run_untuned.py --prompts data/prompts/val.jsonl    # validation prompts, 1 seed -> runs/val_sd35
    python scripts/baselines/run_untuned.py --model sdxl                        # -> runs/test_sdxl
    python scripts/baselines/run_untuned.py --limit 4 --out runs/trial          # quick look

Defaults are the settings of our runs. sd35: 512x512, 40 steps, guidance 4.5. sdxl (the LGTM paper's): 1024x1024,
DDIM, 50 steps, guidance 7.5. Seeds start at 1000: 2 for the test prompts, 1 otherwise. Every image starts from
its seed's CPU noise.

Images: <out>/images/<prompt id>_s<seed>.png; <out>/manifest.jsonl records prompt, direction and all settings.
Default out: runs/<prompt file>_<model>. Existing images are kept, so an interrupted run continues; a run made with
other settings is refused. --overwrite deletes <out> first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.generate import named_jobs  # noqa: E402

DEFAULTS = {"sd35": {"size": 512, "steps": 40, "guidance": 4.5},
            "sdxl": {"size": 1024, "steps": 50, "guidance": 7.5}}
NAMES = {"sd35": "SD3.5-Medium", "sdxl": "SDXL"}


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(DEFAULTS), default="sd35")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (quick trial)")
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts/test.jsonl"))
    ap.add_argument("--out", type=Path, default=None, help="default: runs/<prompt file>_<model>")
    ap.add_argument("--seeds", type=int, default=None, help="images per prompt; default: 2 for the test prompts, else 1")
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--t5-gpu-gb", type=float, default=4.5, help="sd35 only: share of T5 on the GPU in stage 1")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto", help="auto: fp16 for sdxl; for sd35, bf16 if the GPU supports it. Same seed, different dtype: unrelated noise")
    ap.add_argument("--offload", action="store_true", help="sd35 only: if stage 2 runs out of GPU memory")
    ap.add_argument("--overwrite", action="store_true", help="delete <out> and start again")
    a = ap.parse_args(argv)
    for k, v in DEFAULTS[a.model].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.seeds is None:
        a.seeds = 2 if a.prompts.stem == "test" else 1
    a.out = a.out or Path(f"runs/{a.prompts.stem}_{a.model}")
    return a


def check_same_settings(out: Path, want: dict):
    """Stop if <out> already holds images made with other settings."""
    manifest = out / "manifest.jsonl"
    if not manifest.exists():
        return
    with manifest.open() as f:
        have = json.loads(next(f, "{}"))
    diff = [f"{k}: {have[k]} there, {v} now" for k, v in want.items() if k in have and have[k] != v]
    if diff:
        sys.exit(f"{out} was made with other settings ({'; '.join(diff)}): use another --out, or --overwrite")


def main():
    a = parse()
    if not a.prompts.exists():
        sys.exit(f"{a.prompts} not found")
    rows = [json.loads(l) for l in a.prompts.open() if l.strip()][:a.limit]
    jobs = named_jobs(rows, a.seeds, a.base_seed)
    label = NAMES[a.model] + " (untuned)"
    print(f"{label}: {len(jobs)} images, {a.size}x{a.size}, {a.steps} steps, guidance {a.guidance} -> {a.out}")

    if a.out.exists() and a.overwrite:
        shutil.rmtree(a.out)
    want = {"model": label, "size": a.size, "steps": a.steps, "guidance": a.guidance, "prompts_file": str(a.prompts)}
    if a.model == "sdxl" or a.dtype != "auto":
        want["dtype"] = "fp16" if a.dtype == "auto" else a.dtype
    check_same_settings(a.out, want)
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (a.out / "images" / f"{j['image_id']}.png").exists()]
    if not todo:
        print("all images already exist")
        return

    import torch
    from sundial.generate import encode_prompts, generate, initial_noise, load_image_model, load_sdxl, pick_settings
    s = pick_settings("fp16" if a.model == "sdxl" and a.dtype == "auto" else a.dtype)
    check_same_settings(a.out, {"dtype": s["dtype"]})
    print(f"GPU: {s['gpu']} ({s['gpu_gb']} GB). Number type: {s['dtype']}.", flush=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[s["dtype"]]
    grid = (1, {"sd35": 16, "sdxl": 4}[a.model], a.size // 8, a.size // 8)

    def make_latents(job):
        return initial_noise(grid, job["seed"], dtype)

    if a.model == "sd35":
        print(f"Stage 1/2: encoding {len({j['prompt'] for j in todo})} prompts ...", flush=True)
        embeddings = encode_prompts([j["prompt"] for j in todo], s["dtype"], t5_gpu_gb=a.t5_gpu_gb)
        print("Stage 2/2: loading the image model ...", flush=True)
        pipe = load_image_model(s["dtype"], a.offload)
    else:
        print("Loading SDXL (parts move to the GPU only while in use) ...", flush=True)
        pipe = load_sdxl(dtype=s["dtype"])
        embeddings = {j["prompt"]: {"prompt": j["prompt"]} for j in todo}

    meta = {"model": label, "prompts_file": str(a.prompts), **s}
    generate(pipe, todo, embeddings, a.out, steps=a.steps, guidance=a.guidance, size=a.size,
             meta=meta, make_latents=make_latents)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()