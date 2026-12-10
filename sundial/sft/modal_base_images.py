"""Untuned SD3.5-Medium images of the 3,000 training prompts for the SFT dataset, scored with PickScore. Modal.

Run from the repo root (any environment with modal and Pillow):
  modal run sundial/sft/modal_base_images.py                    # pilot: 5 prompts per block -> runs/train_sd35_pilot
  modal run --detach sundial/sft/modal_base_images.py --full    # all 3,000 prompts (3,000 images) -> runs/train_sd35
  modal run sundial/sft/modal_base_images.py --full --skip-gen  # redo the manifest + sheets from the saved images

Steps (settings: sundial/sft/base_images.py SETTINGS, the same as val_sd35 / test_sd35):
  1. generate  L40S shards: SD3.5-M 512 px, 40 steps, CFG 4.5, bf16; seed 1000 for every prompt (seed_index 0),
               no mirrored copies. Saved as JPG q90 on volume sundial-baselines (runs/<run>/images/)
               and locally (runs/<run>/images/<id>_s<seed_index>.jpg). PickScore on the saved JPG, same container.
  2. manifest  image_id, filename, seed_index, seed, every train.jsonl field, pickscore -> manifest.jsonl,
               in runs/<run>/ and results/<run>/ (git). No SSIS: the SFT data does not use it.
  3. sheets    runs/<run>/sheets_dir/ (prompts with a side) and sheets_nodir/: sheet_<n>.jpg (2x2, 1024 px,
               image_id only on each tile) + runs/<run>/sheets_index.csv
Only training prompts are used: the run stops if any matches a val, test or base200 prompt.
Existing images are skipped (resumable); a run folder made with other settings is refused.
"""
import json
import subprocess
import sys
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
sys.path.insert(0, str(ROOT))
from sundial.sft.base_images import SETTINGS  # noqa: E402

VOL, CACHE = "/vol", "/cache"
BASE200_KEY = "14450bb^:data/labelsets/base200/key.json"  # removed from the repo in 14450bb; read back from git

app = modal.App("sundial-sft-base")
vol = modal.Volume.from_name("sundial-baselines", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

image = (  # same pins as sundial/baselines/modal_lgtm.py
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("diffusers==0.32.2", "transformers==4.47.1", "accelerate==1.2.1", "sentencepiece==0.2.0",
                 "protobuf==5.29.2", "huggingface_hub", "numpy", "pillow")
    .env({"HF_HOME": f"{CACHE}/hf"})
    .add_local_dir(ROOT / "sundial", "/root/sundial", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface-aryaman")], timeout=4 * 3600)
def generate_shard(run: str, jobs: list) -> list:
    """Make the shard's missing images, PickScore every image of the shard; return scores and JPG bytes."""
    import time

    import torch
    from PIL import Image

    sys.path.insert(0, "/root")
    from sundial.generate import encode_prompts, load_image_model
    from sundial.reward.preference import PickScorer, scoring_text

    s = SETTINGS
    vol.reload()
    d = Path(VOL) / "runs" / run
    (d / "images").mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (d / j["filename"]).exists()]
    print(f"{len(jobs)} images in shard, {len(todo)} to generate", flush=True)
    if todo:
        emb = encode_prompts([j["row"]["prompt"] for j in todo], s["dtype"], t5_gpu_gb=40, batch_size=1)
        cache.commit()
        pipe = load_image_model(s["dtype"])
        t0 = time.time()
        for k, j in enumerate(todo):
            e = {n: v.to("cuda") for n, v in emb[j["row"]["prompt"]].items()}
            im = pipe(**e, num_inference_steps=s["steps"], guidance_scale=s["guidance"], height=s["size"],
                      width=s["size"], generator=torch.Generator("cpu").manual_seed(int(j["seed"]))).images[0]
            part = d / (j["filename"] + ".part")
            im.save(part, format="JPEG", quality=s["jpg_quality"])
            part.rename(d / j["filename"])
            if (k + 1) % 25 == 0 or k + 1 == len(todo):
                vol.commit()
                per = (time.time() - t0) / (k + 1)
                print(f"  [{k + 1}/{len(todo)}] {per:.1f}s per image, ~{per * (len(todo) - k - 1) / 60:.0f} min left",
                      flush=True)
        del pipe, emb
        torch.cuda.empty_cache()
    scorer = PickScorer("cuda")
    ims = [Image.open(d / j["filename"]).convert("RGB") for j in jobs]  # the saved JPG, as the dataset stores it
    texts = [scoring_text(j["row"]["objects"], j["row"]["scene"]) for j in jobs]
    scores = scorer(ims, texts)  # untuned images of training prompts: the R_pref baseline
    return [{"image_id": j["image_id"], "filename": j["filename"], "pickscore_text": t, "pickscore": sc,
             "jpg": (d / j["filename"]).read_bytes()} for j, t, sc in zip(jobs, texts, scores)]


def held_out_prompts() -> list:
    from sundial.sft.base_images import read_jsonl
    rows = read_jsonl(ROOT / "data/prompts/val.jsonl") + read_jsonl(ROOT / "data/prompts/test.jsonl")
    key = subprocess.run(["git", "-C", str(ROOT), "show", BASE200_KEY], capture_output=True, text=True)
    if key.returncode != 0:
        raise SystemExit(f"cannot read the base200 prompts from git ({BASE200_KEY}): {key.stderr.strip()}")
    return rows + list(json.loads(key.stdout).values())


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@app.local_entrypoint()
def main(full: bool = False, run: str = "", shards: int = 10, skip_gen: bool = False):
    from sundial.sft.base_images import (build_jobs, check_prompts, manifest_rows, pilot_rows, read_jsonl, shard,
                                         write_sheets)
    run = run or ("train_sd35" if full else "train_sd35_pilot")
    rows = read_jsonl(ROOT / "data/prompts/train.jsonl")
    check_prompts(rows, held_out_prompts())
    jobs = build_jobs(rows if full else pilot_rows(rows))
    run_dir, res_dir = ROOT / "runs" / run, ROOT / "results" / run
    print(f"{run}: {len({j['row']['id'] for j in jobs})} prompts, {len(jobs)} images")

    settings = dict(SETTINGS, prompts_file="data/prompts/train.jsonl", prompts="all" if full else "pilot (5 per block)")
    old = run_dir / "settings.json"
    if old.exists() and json.loads(old.read_text()) != settings:
        raise SystemExit(f"{run_dir} was made with other settings: {old.read_text()}. Use another --run.")
    for d in (run_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
        (d / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")

    # 1. generate + PickScore
    ps_path = run_dir / "pickscore.jsonl"
    if not skip_gen:
        (run_dir / "images").mkdir(parents=True, exist_ok=True)
        groups = shard(jobs, shards)
        print(f"generating on {len(groups)} L40S container(s)")
        ps = []
        for out in generate_shard.starmap([(run, g) for g in groups]):
            for r in out:
                (run_dir / r["filename"]).write_bytes(r.pop("jpg"))
                ps.append(r)
            print(f"  shard done: {len(ps)}/{len(jobs)} images downloaded", flush=True)
        write_jsonl(ps_path, ps)
    pickscores = {r["image_id"]: r["pickscore"] for r in read_jsonl(ps_path)}
    have = {p.name for p in (run_dir / "images").glob("*.jpg")}
    missing = [j["image_id"] for j in jobs if Path(j["filename"]).name not in have]
    if missing:
        raise SystemExit(f"{len(missing)} images missing locally, e.g. {missing[:3]}")

    # 2. the manifest
    final = manifest_rows(jobs, pickscores)
    write_jsonl(run_dir / "manifest.jsonl", final)
    write_jsonl(res_dir / "manifest.jsonl", final)

    # 3. contact sheets
    n = write_sheets(run_dir, jobs)
    print(f"manifest ({len(final)} rows) -> {res_dir / 'manifest.jsonl'} and {run_dir / 'manifest.jsonl'}")
    print(f"contact sheets {n} -> {run_dir}/sheets_dir, sheets_nodir; index {run_dir / 'sheets_index.csv'}")
