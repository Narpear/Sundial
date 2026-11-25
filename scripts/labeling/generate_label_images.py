"""Generate the images we label (needs the `sundial-train` conda env and an NVIDIA GPU, 8 GB is enough).

    python scripts/labeling/generate_label_images.py            # LABEL_SET_SPEC: 120 validation + 12 practice images
    python scripts/labeling/generate_label_images.py --resume   # finish an interrupted run
    python scripts/labeling/generate_label_images.py --demo     # drawn stand-ins, no GPU (for trying things out)

Untuned SD3.5-Medium, one image per prompt (seed 1000), 40 steps, guidance 4.5, 512x512.
Runs in two stages to fit small GPUs; see sundial/generate.py for why.
Deletes runs/label_images/ first unless --resume. Writes images/, manifest.jsonl, selection.jsonl.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.labeling.labelset import LABEL_SET_SPEC, PRACTICE_SPEC, select_label_prompts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, default=Path("data/prompts/prompts.jsonl"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--t5-gpu-gb", type=float, default=4.5,
                    help="how much of T5 goes on the GPU in stage 1 (lower it if stage 1 runs out of GPU memory)")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    ap.add_argument("--offload", action="store_true", help="only if stage 2 runs out of GPU memory")
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    out = args.out or Path("runs/demo_label_images" if args.demo else "runs/label_images")

    if not args.prompts.exists():
        sys.exit(f"{args.prompts} not found: run `python scripts/data/build_prompts.py` first")
    rows = [json.loads(l) for l in args.prompts.open()]
    selected = select_label_prompts(rows, LABEL_SET_SPEC, PRACTICE_SPEC)
    print(f"{len(selected)} prompts selected "
          f"({sum(r['purpose'] == 'main' for r in selected)} main, {sum(r['purpose'] == 'practice' for r in selected)} practice)")

    if out.exists() and not args.resume:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    if args.demo:
        from sundial.labeling.demo import make_demo_run
        make_demo_run(out, selected)
    else:
        from sundial.generate import build_jobs, encode_prompts, generate, load_image_model, pick_settings
        s = pick_settings(args.dtype)
        print(f"GPU: {s['gpu']} ({s['gpu_gb']} GB). Number type: {s['dtype']}.", flush=True)
        jobs = build_jobs(selected, seeds=1, base_seed=1000, run_tag="label_images")
        todo = [j for j in jobs if not (out / "images" / f"{j['image_id']}.png").exists()]
        print(f"Stage 1/2: encoding {len(todo)} prompts ...", flush=True)
        embeddings = encode_prompts([j["prompt"] for j in todo], s["dtype"], t5_gpu_gb=args.t5_gpu_gb)
        print("Stage 2/2: loading the image model and generating on the GPU ...", flush=True)
        pipe = load_image_model(s["dtype"], args.offload)
        generate(pipe, todo, embeddings, out, steps=args.steps, meta={"model": "SD3.5-Medium (untuned)", **s})

    with (out / "selection.jsonl").open("w") as f:
        for r in selected:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()