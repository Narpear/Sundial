"""Baseline images on Modal: untuned SD3.5-Medium on held-out prompts, as written and with prompt engineering.

Uses the same generation code as the label images (sundial/generate.py), on one 48 GB GPU, so the
whole T5 encoder fits on the GPU and no splitting is needed.

What it generates (all held-out, single-object, with a direction; balanced left/right):
  32 prompts from each of test_new_objects, test_new_scenes, test_new_wording  -> 96 prompts
  method "base"        the prompt as written
  method "prompt_eng"  the prompt plus an explicit light-and-shadow phrase
  4 seeds per prompt and method                                                 -> 768 images
Seed 0 of "base" is the single-sample baseline; the best of the 4 "base" seeds by reward is best-of-4.

One-time:
  pip install modal && modal token new
  accept the license on https://huggingface.co/stabilityai/stable-diffusion-3.5-medium
  modal secret create huggingface HF_TOKEN=<your Hugging Face token>

Run (from the repo root):
  modal run --detach sundial/baselines/modal_generate.py --set heldout_v1
  modal volume get sundial-baselines heldout_v1 runs/baselines/
Images and manifest.jsonl land on the "sundial-baselines" volume under <set>/, committed every 64 images.
"""
import hashlib
import json
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
VOL = "/vol"
CACHE = "/cache"

SPLITS = ("test_new_objects", "test_new_scenes", "test_new_wording")
PER_SPLIT = 32          # 16 left + 16 right per split
SEEDS = 4
BASE_SEED = 2000
CHUNK = 64              # images between volume commits

app = modal.App("sundial-generate")
vol = modal.Volume.from_name("sundial-baselines", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("diffusers==0.32.2", "transformers==4.47.1", "accelerate==1.2.1", "sentencepiece==0.2.0",
           "protobuf==5.29.2", "huggingface_hub")
    .env({"HF_HOME": f"{CACHE}/hf"})
    .add_local_dir(ROOT / "sundial", "/root/sundial", ignore=["**/__pycache__"])
)


def stable_order(rows, salt):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{salt}:{r['id']}".encode()).hexdigest())


def select_prompts(rows):
    """PER_SPLIT single-object directional prompts per held-out split, half left and half right."""
    out = []
    for split in SPLITS:
        for d in ("left", "right"):
            pool = [r for r in rows if r["split"] == split and r.get("direction") == d and len(r["objects"]) == 1]
            out += stable_order(pool, split)[:PER_SPLIT // 2]
    return out


def engineer(row):
    """The prompt engineering baseline: say the light side and the shadow side explicitly."""
    d = row["direction"]
    o = "right" if d == "left" else "left"
    return dict(row, id=row["id"] + "-pe",
                prompt=f"{row['prompt']}, strong directional sunlight from the {d}, "
                       f"long hard shadow cast to the {o} on the ground")


@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface")], timeout=4 * 3600)
def generate_set(set_name: str, jobs: list):
    import sys
    sys.path.insert(0, "/root")
    from sundial.generate import encode_prompts, generate, load_image_model, pick_settings

    out = Path(VOL) / set_name
    out.mkdir(parents=True, exist_ok=True)
    s = pick_settings("auto")
    print(f"GPU: {s['gpu']} ({s['gpu_gb']} GB), {s['dtype']}; {len(jobs)} images", flush=True)
    todo = [j for j in jobs if not (out / "images" / f"{j['image_id']}.png").exists()]
    if not todo:
        print("all images already exist")
        return
    embeddings = encode_prompts([j["prompt"] for j in todo], s["dtype"], t5_gpu_gb=40)
    cache.commit()  # keep the downloaded weights for next time
    pipe = load_image_model(s["dtype"])
    for k in range(0, len(todo), CHUNK):
        generate(pipe, todo[k:k + CHUNK], embeddings, out, meta={"model": "SD3.5-Medium (untuned)", **s})
        vol.commit()
        print(f"committed {min(k + CHUNK, len(todo))}/{len(todo)}", flush=True)


@app.local_entrypoint()
def main(set: str = "heldout_v1"):
    import sys
    sys.path.insert(0, str(ROOT))
    from sundial.generate import build_jobs

    rows = [json.loads(l) for l in (ROOT / "data/prompts/prompts.jsonl").open()]
    chosen = select_prompts(rows)
    jobs = []
    for method, prows in (("base", chosen), ("prompt_eng", [engineer(r) for r in chosen])):
        for j, r in zip(build_jobs(prows, seeds=SEEDS, base_seed=BASE_SEED, run_tag=f"{set}|{method}"),
                        [r for r in prows for _ in range(SEEDS)]):
            jobs.append(dict(j, method=method, base_prompt_id=r["id"].removesuffix("-pe"),
                             seed_index=j["seed"] - BASE_SEED))
    print(f"{len(chosen)} prompts x {SEEDS} seeds x 2 methods = {len(jobs)} images -> volume sundial-baselines/{set}/")
    generate_set.remote(set, jobs)
    print(f"done. Next: modal volume get sundial-baselines {set} runs/baselines/")