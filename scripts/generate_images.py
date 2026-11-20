"""Generate images with untuned SD3.5-Medium for any prompt file (needs the sundial-train env and an
NVIDIA GPU; 8 GB is enough). Same model, settings and two-stage memory trick as the label images.

    python scripts/generate_images.py                                   # the 96 test prompts
    python scripts/generate_images.py --prompts data/prompts/flow_grpo/test_metadata.jsonl \\
        --out runs/test96_sd35 --seeds 1 --base-seed 1000
    python scripts/generate_images.py --resume                          # finish an interrupted run

Images are named <prompt id>_s<seed>.png, so results from different methods (e.g. LGTM) on the same
prompts and seeds can be matched by file name. Writes <out>/images/ and <out>/manifest.jsonl (one
line per image with the prompt, direction, split and settings). Deletes <out> first unless --resume.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_jobs(rows: list[dict], seeds: int, base_seed: int) -> list[dict]:
    """One job per (prompt, seed); image ids are readable: <prompt id>_s<seed>."""
    keep = ("prompt", "direction", "split", "template", "phrasing", "objects", "scene", "expects_shadow")
    return [{"prompt_id": r["id"], "image_id": f"{r['id']}_s{base_seed + k}", "seed": base_seed + k,
             **{x: r.get(x) for x in keep}}
            for r in rows for k in range(seeds)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts/flow_grpo/test_metadata.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("runs/test96_sd35"))
    ap.add_argument("--seeds", type=int, default=1, help="images per prompt")
    ap.add_argument("--base-seed", type=int, default=1000, help="first seed (the label images used 1000)")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    ap.add_argument("--t5-gpu-gb", type=float, default=4.5,
                    help="how much of T5 goes on the GPU in stage 1 (lower it if stage 1 runs out of GPU memory)")
    ap.add_argument("--offload", action="store_true", help="only if stage 2 runs out of GPU memory")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not args.prompts.exists():
        sys.exit(f"{args.prompts} not found")
    rows = [json.loads(l) for l in args.prompts.open() if l.strip()]
    jobs = make_jobs(rows, args.seeds, args.base_seed)
    print(f"{len(rows)} prompts x {args.seeds} seed(s) = {len(jobs)} images -> {args.out}")

    if args.out.exists() and not args.resume:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (args.out / "images" / f"{j['image_id']}.png").exists()]
    if not todo:
        print("all images already exist")
        return

    from sundial.generate import encode_prompts, generate, load_image_model, pick_settings
    s = pick_settings(args.dtype)
    print(f"GPU: {s['gpu']} ({s['gpu_gb']} GB). Number type: {s['dtype']}.", flush=True)
    print(f"Stage 1/2: encoding {len({j['prompt'] for j in todo})} prompts ...", flush=True)
    embeddings = encode_prompts([j["prompt"] for j in todo], s["dtype"], t5_gpu_gb=args.t5_gpu_gb)
    print("Stage 2/2: loading the image model and generating on the GPU ...", flush=True)
    pipe = load_image_model(s["dtype"], args.offload)
    generate(pipe, todo, embeddings, args.out, steps=args.steps, guidance=args.guidance, size=args.size,
             meta={"model": "SD3.5-Medium (untuned)", "prompts_file": str(args.prompts), **s})
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()