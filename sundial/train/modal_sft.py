"""Small SFT test on Modal: does supervised fine-tuning on relabelled self-generated images teach the
direction word? (sundial/train/sft_data.py explains the data.)

    modal run sundial/train/modal_sft.py --step gen --data sft_data_v1 --n 1600     # images + SSIS labels
    modal run sundial/train/modal_sft.py --step sft --name sft_v1 --data sft_data_v1  # LoRA SFT + evaluations
    modal run sundial/train/modal_sft.py --step fetch --name sft_v1                  # -> runs/sft_v1/

Everything matches the RL setup: SD3.5-M at 512 px; images made with Flow-GRPO's evaluation sampler
(pipeline_with_logprob, 40 steps, guidance 4.5, noise_level 0, empty negative prompt); text embeddings with
max_sequence_length 128; Flow-GRPO's LoRA (r 32, alpha 64, same target modules), saved with
save_pretrained so `config.train.lora_path` can load it. Training prompts are Flow-GRPO training prompts with
a direction, minus the 4 matched-pair scenes, which are held out.

Evaluations (fixed seeds; the "left" and "right" versions of a scene share a seed):
  eval/       held-out: the 4 matched-pair scenes x left/right x 4 seeds (as runs/pairs_v1/eval)
  eval_seen/  seen: 4 training scenes x left/right x 4 seeds (positive control: can it fit what it saw?)
Each step_*/ has images/, manifest.jsonl, pairs.jsonl, scores.csv (offset = sundial.reward measured_offset),
so scripts/train/pair_split.py reads them.
"""
from __future__ import annotations

import io
import json
import os
import random
import tarfile
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
REMOTE = "/root/sundial_repo"
OUT, CACHE = "/out", "/cache"
MODEL = "stabilityai/stable-diffusion-3.5-medium"
SAMPLER = dict(num_inference_steps=40, guidance_scale=4.5, height=512, width=512, noise_level=0)
MAX_SEQ = 128

app = modal.App("sundial-sft")
out_vol = modal.Volume.from_name("sundial-train", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)
_ignore = ["**/__pycache__/**", "**/.git/**", "**/*.pyc"]
image = (   # the same pins as sundial/train/modal_train.py
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.40.0", "accelerate==1.4.0", "diffusers==0.33.1", "peft==0.10.0",
                 "numpy==1.26.4", "pillow==10.4.0", "tqdm==4.67.1", "wandb==0.18.7", "huggingface-hub==0.29.1",
                 "tokenizers==0.19.1", "sentencepiece", "protobuf", "absl-py", "ml_collections", "scipy==1.15.2",
                 "modal==1.6.4")
    .env({"HF_HOME": f"{CACHE}/hf", "PYTHONUNBUFFERED": "1",
          "PYTHONPATH": f"{REMOTE}:{REMOTE}/third_party/flow_grpo"})
    .add_local_dir(ROOT / "third_party/flow_grpo", f"{REMOTE}/third_party/flow_grpo", ignore=_ignore)
    .add_local_dir(ROOT / "sundial", f"{REMOTE}/sundial", ignore=_ignore)
    .add_local_dir(ROOT / "data/prompts/flow_grpo", f"{REMOTE}/data/prompts/flow_grpo")
    .add_local_dir(ROOT / "data/reward", f"{REMOTE}/data/reward")
)
GPU = dict(image=image, gpu="A100-80GB", volumes={OUT: out_vol, CACHE: cache}, timeout=3 * 3600,
           secrets=[modal.Secret.from_name(os.environ.get("SUNDIAL_HF_SECRET", "huggingface"))])


# ------------------------------------------------------------------------------------------ helpers (remote)
def _read(p):
    return [json.loads(l) for l in Path(p).open()]


def _write(p, rows):
    Path(p).write_text("".join(json.dumps(r) + "\n" for r in rows))


def _pipeline():
    import torch
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    pipe.vae.to(dtype=torch.float32)          # as Flow-GRPO
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _embed(pipe, prompts):
    import torch
    from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
    with torch.no_grad():
        pe, pp = encode_prompt([pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3],
                               [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3], prompts, MAX_SEQ)
    return pe.to("cuda"), pp.to("cuda")


def _generate(pipe, prompts, seeds, batch=16, embeds=None):
    """Flow-GRPO's evaluation sampler; one generator per image so results don't depend on batching."""
    import torch
    from PIL import Image
    from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
    neg_pe, neg_pp = _embed(pipe, [""])
    out = []
    for i in range(0, len(prompts), batch):
        ps, ss = prompts[i:i + batch], seeds[i:i + batch]
        pe, pp = embeds(i, i + len(ps)) if embeds else _embed(pipe, ps)
        gens = [torch.Generator("cuda").manual_seed(int(s)) for s in ss]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ims, _, _ = pipeline_with_logprob(pipe, prompt_embeds=pe, pooled_prompt_embeds=pp,
                                              negative_prompt_embeds=neg_pe.repeat(len(ps), 1, 1),
                                              negative_pooled_prompt_embeds=neg_pp.repeat(len(ps), 1),
                                              generator=gens, output_type="pt", **SAMPLER)
        for im in ims:
            arr = (im.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
            out.append(Image.fromarray(arr))
    return out


def _png(im):
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def _ssis():
    return modal.Cls.from_name("sundial-verifier", "SSISService")()


def _held_out_and_excluded():
    from sundial.train.datasets import build
    d = build("pairs", Path("/tmp/pairs_dataset"), Path(f"{REMOTE}/data/prompts/flow_grpo"))
    test = _read(d / "test_metadata.jsonl")                       # 8 prompts x 4 copies, ids ...-n{k}
    excluded = {r["id"].removesuffix("-swap") for r in _read(d / "train_metadata.jsonl")}
    return test, excluded


def _evaluate(pipe, rows, folder, embeds=None):
    """Generate rows (seed = the k in id ...-n{k}), score with SSIS, write the pair_split.py layout."""
    import csv
    from sundial.reward.direction import measured_offset
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    seeds = [int(r["id"].rsplit("-n", 1)[1]) for r in rows]
    ims = _generate(pipe, [r["prompt"] for r in rows], seeds, embeds=embeds)
    ssis = _ssis()
    res = [x for i in range(0, len(ims), 32) for x in ssis.detect.remote([_png(im) for im in ims[i:i + 32]])]
    man, prs, sc = [], [], []
    for i, (r, im, x) in enumerate(zip(rows, ims, res)):
        iid = f"img_{i:04d}"
        im.save(folder / "images" / f"{iid}.png")
        off = measured_offset(x["pairs"], x["mirror_pairs"], x["hw"][1])
        man.append({"image_id": iid, "id": r["id"], "prompt": r["prompt"], "direction": r["direction"],
                    "path": f"images/{iid}.png", "seed": seeds[i]})
        prs.append({"image_id": iid, **x})
        sc.append({"image_id": iid, "direction": r["direction"], "offset": "" if off is None else f"{off:.4f}"})
    _write(folder / "manifest.jsonl", man)
    _write(folder / "pairs.jsonl", prs)
    with (folder / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "direction", "offset"])
        w.writeheader()
        w.writerows(sc)
    from collections import defaultdict
    by = defaultdict(lambda: {"left": [], "right": []})
    for r, s in zip(rows, sc):
        if s["offset"] != "" and r.get("direction") in ("left", "right"):
            by[r["id"].rsplit("-n", 1)[0].removesuffix("-swap")][r["direction"]].append(
                max(-1, min(1, float(s["offset"]))))
    gaps = [sum(v["left"]) / len(v["left"]) - sum(v["right"]) / len(v["right"]) for v in by.values()
            if v["left"] and v["right"]]
    return sum(gaps) / len(gaps) if gaps else float("nan")


# ------------------------------------------------------------------------------------------ step 1: data
@app.function(**GPU)
def gen(data: str, n: int, seed: int = 0):
    _, excluded = _held_out_and_excluded()
    pool = [r for r in _read(f"{REMOTE}/data/prompts/flow_grpo/train_metadata.jsonl")
            if r.get("direction") in ("left", "right") and r["id"] not in excluded]
    random.Random(seed).shuffle(pool)
    rows = pool[:n]
    out = Path(OUT) / data
    (out / "images").mkdir(parents=True, exist_ok=True)
    pipe = _pipeline()
    ssis = _ssis()
    calls, done = [], []
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        ims = _generate(pipe, [r["prompt"] for r in chunk], [seed * 100000 + i + j for j in range(len(chunk))])
        for j, (r, im) in enumerate(zip(chunk, ims)):
            im.save(out / "images" / f"{r['id']}.png")
        calls.append((chunk, ssis.detect.spawn([_png(im) for im in ims])))
        print(f"[gen] {i + len(chunk)}/{len(rows)} images", flush=True)
    for chunk, call in calls:
        for r, x in zip(chunk, call.get()):
            done.append({**r, "image": f"images/{r['id']}.png", "hw": x["hw"], "pairs": x["pairs"],
                         "mirror_pairs": x["mirror_pairs"]})
    _write(out / "data.jsonl", done)
    out_vol.commit()
    from sundial.train.sft_data import clear_offset
    kept = sum(clear_offset(r["pairs"], r["mirror_pairs"], r["hw"][1]) is not None for r in done)
    print(f"[gen] {len(done)} images, {kept} with a clear sideways shadow -> {out}", flush=True)


# ------------------------------------------------------------------------------------------ step 2: SFT
@app.function(**GPU)
def sft(name: str, data: str, steps: int, eval_every: int, lr: float = 1e-4, batch: int = 8, seed: int = 0,
        eval_seeds: int = 4):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.training_utils import compute_density_for_timestep_sampling
    from peft import LoraConfig, get_peft_model
    from PIL import Image, ImageOps
    from sundial.train.sft_data import clear_offset, mirrored, relabel

    torch.manual_seed(seed)
    src = Path(OUT) / data
    run = Path(OUT) / name
    run.mkdir(parents=True, exist_ok=True)

    # ---- examples: relabelled + mirrored
    examples = []
    for r in _read(src / "data.jsonl"):
        off = clear_offset(r["pairs"], r["mirror_pairs"], r["hw"][1])
        if off is None:
            continue
        ex = relabel(r, off)
        examples.append({**ex, "flip": False, "image": r["image"]})
        examples.append({**mirrored(ex), "flip": True, "image": r["image"]})
    _write(run / "sft_examples.jsonl", examples)
    held, _ = _held_out_and_excluded()
    held = [r for r in held if int(r["id"].rsplit("-n", 1)[1]) < eval_seeds]
    # positive control: 4 training scenes (from distinct settings), both words, same seeds
    rng = random.Random(seed)
    firsts = [e for e in examples if not e["flip"]]
    rng.shuffle(firsts)
    seen, settings = [], set()
    for e in firsts:
        if e.get("setting") in settings:
            continue
        settings.add(e.get("setting"))
        # ids from the source prompt, so the two versions share a scene key (a relabelled id ends in -swap)
        base = {**e, "id": e["source_id"]} if e["direction"] == "left" else {**mirrored(e), "id": e["source_id"]}
        for row in (base, {**mirrored(base), "id": e["source_id"] + "-swap"}):
            seen += [{**row, "id": f"{row['id']}-n{k}"} for k in range(eval_seeds)]
        if len(settings) == 4:
            break
    (run / "settings.json").write_text(json.dumps(dict(data=data, steps=steps, eval_every=eval_every, lr=lr,
                                                       batch=batch, seed=seed, n_examples=len(examples),
                                                       n_images=len(firsts), sampler=SAMPLER), indent=1))
    print(f"[sft] {len(examples)} examples ({len(firsts)} images + mirrors), "
          f"{sum(e['relabelled'] for e in firsts)} relabelled", flush=True)

    # ---- encode once: latents (VAE, fp32) and text embeddings
    pipe = _pipeline()
    vae = pipe.vae
    lat, pes, pps = [], [], []
    for i in range(0, len(examples), 16):
        chunk = examples[i:i + 16]
        ims = []
        for e in chunk:
            im = Image.open(src / e["image"]).convert("RGB")
            ims.append(ImageOps.mirror(im) if e["flip"] else im)
        x = torch.stack([torch.from_numpy(__import__("numpy").asarray(im)).permute(2, 0, 1) for im in ims])
        x = (x.float().cuda() / 127.5) - 1.0
        with torch.no_grad():
            z = vae.encode(x).latent_dist.sample()
        lat.append(((z - vae.config.shift_factor) * vae.config.scaling_factor).to(torch.bfloat16))
        pe, pp = _embed(pipe, [e["prompt"] for e in chunk])
        pes.append(pe.to(torch.bfloat16))
        pps.append(pp.to(torch.bfloat16))
    lat, pes, pps = torch.cat(lat), torch.cat(pes), torch.cat(pps)
    held_emb = [_embed(pipe, [r["prompt"] for r in held])]
    seen_emb = [_embed(pipe, [r["prompt"] for r in seen])]

    # ---- Flow-GRPO's LoRA
    tr = pipe.transformer
    tr.requires_grad_(False)
    tr = get_peft_model(tr, LoraConfig(r=32, lora_alpha=64, init_lora_weights="gaussian", target_modules=[
        "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
        "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]))
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    pipe.transformer = tr
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL, subfolder="scheduler")
    all_t, all_s = sched.timesteps.cuda(), sched.sigmas.cuda()

    def evaluate(step):
        tr.eval()
        g_h = _evaluate(pipe, held, run / "eval" / f"step_{step:05d}", embeds=lambda a, b: (held_emb[0][0][a:b],
                                                                                          held_emb[0][1][a:b]))
        g_s = _evaluate(pipe, seen, run / "eval_seen" / f"step_{step:05d}",
                        embeds=lambda a, b: (seen_emb[0][0][a:b], seen_emb[0][1][a:b]))
        tr.train()
        print(f"[sft] step {step}: gap held-out {g_h:+.2f}, seen {g_s:+.2f}", flush=True)
        with (run / "gaps.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, "gap_held_out": g_h, "gap_seen": g_s}) + "\n")
        out_vol.commit()

    log = (run / "train_log.jsonl").open("w")
    evaluate(0)
    n = len(examples)
    order = []
    for step in range(1, steps + 1):
        if len(order) < batch:
            order += torch.randperm(n).tolist()
        idx, order = order[:batch], order[batch:]
        z, pe, pp = lat[idx], pes[idx], pps[idx]
        noise = torch.randn_like(z)
        u = compute_density_for_timestep_sampling("logit_normal", batch, logit_mean=0.0, logit_std=1.0)
        k = (u * sched.config.num_train_timesteps).long()
        t, s = all_t[k], all_s[k].view(-1, 1, 1, 1).to(z.dtype)
        noisy = (1 - s) * z + s * noise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = tr(hidden_states=noisy, timestep=t, encoder_hidden_states=pe, pooled_projections=pp,
                      return_dict=False)[0]
        loss = ((pred.float() - (noise - z).float()) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        log.write(json.dumps({"step": step, "loss": loss.item()}) + "\n")
        if step % 25 == 0:
            log.flush()
            print(f"[sft] step {step}/{steps} loss {loss.item():.4f}", flush=True)
        if step % eval_every == 0 or step == steps:
            evaluate(step)
    log.close()
    tr.save_pretrained(str(run / "lora"))
    out_vol.commit()
    print(f"[sft] done -> {run}", flush=True)


# ------------------------------------------------------------------------------------------ step 3: validation
@app.function(**GPU)
def val(name: str, lora_run: str):
    """The held-out validation prompts that ask for a direction, one seed each, generated without and with
    the SFT LoRA from `lora_run` (same seeds), scored like the other evaluations -> /out/<name>/{base,sft}/."""
    from peft import PeftModel
    rows = [r for r in _read(f"{REMOTE}/data/prompts/flow_grpo/test_metadata.jsonl")
            if r.get("direction") in ("left", "right")]
    rows = [{**r, "id": f"{r['id']}-n{1000 + i}"} for i, r in enumerate(rows)]   # seed per prompt
    run = Path(OUT) / name
    pipe = _pipeline()
    _evaluate(pipe, rows, run / "base")
    out_vol.commit()
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(Path(OUT) / lora_run / "lora"))
    pipe.transformer.eval()
    _evaluate(pipe, rows, run / "sft")
    _write(run / "prompts.jsonl", rows)
    out_vol.commit()
    print(f"[val] done -> {run}", flush=True)


@app.function(**GPU)
def val_rl(name: str, sft_run: str, rl_run: str, step: int):
    """The same validation prompts and seeds as val(), with the SFT LoRA merged and an RL checkpoint
    (sundial/train/modal_train.py --step rlsft) on top -> /out/<name>/rl_<step>/."""
    from peft import PeftModel
    rows = _read(Path(OUT) / name / "prompts.jsonl")
    pipe = _pipeline()
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(Path(OUT) / sft_run / "lora")).merge_and_unload()
    ck = Path(OUT) / rl_run / "checkpoints" / f"checkpoint-{step}" / "lora"
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(ck))
    pipe.transformer.eval()
    _evaluate(pipe, rows, Path(OUT) / name / f"rl_{step}")
    out_vol.commit()
    print(f"[val] done -> {name}/rl_{step}", flush=True)


@app.function(**GPU)
def val_one(name: str, lora_run: str, tag: str):
    """The same validation prompts and seeds as val(), with one LoRA (e.g. an RL-only run's) -> /out/<name>/<tag>/."""
    from peft import PeftModel
    rows = _read(Path(OUT) / name / "prompts.jsonl")
    pipe = _pipeline()
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(Path(OUT) / lora_run / "lora"))
    pipe.transformer.eval()
    _evaluate(pipe, rows, Path(OUT) / name / tag)
    out_vol.commit()
    print(f"[val] done -> {name}/{tag}", flush=True)


@app.function(**GPU)
def val_nodir(name: str, rl_only: str, sft_run: str, rl_run: str, rl_steps: str = "40,80"):
    """The validation prompts WITHOUT a direction, one seed each, for every model in one container (the model is
    loaded once; LoRAs are swapped): base, RL only, SFT, SFT + RL checkpoints -> /out/<name>/nodir/<model>/."""
    from peft import PeftModel
    rows = [r for r in _read(f"{REMOTE}/data/prompts/flow_grpo/test_metadata.jsonl") if not r.get("direction")]
    rows = [{**r, "id": f"{r['id']}-n{2000 + i}"} for i, r in enumerate(rows)]   # seed per prompt
    out = Path(OUT) / name / "nodir"
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "prompts.jsonl", rows)
    pipe = _pipeline()
    base_tr = pipe.transformer

    def run_eval(tag):
        pipe.transformer.eval()
        _evaluate(pipe, rows, out / tag)
        out_vol.commit()
        print(f"[nodir] {tag} done", flush=True)

    run_eval("base")
    pipe.transformer = PeftModel.from_pretrained(base_tr, str(Path(OUT) / rl_only / "lora"))
    run_eval(rl_only)
    base_tr = pipe.transformer.unload()
    pipe.transformer = PeftModel.from_pretrained(base_tr, str(Path(OUT) / sft_run / "lora"))
    run_eval("sft")
    merged = pipe.transformer.merge_and_unload()
    for st in rl_steps.split(","):
        ck = Path(OUT) / rl_run / "checkpoints" / f"checkpoint-{st}" / "lora"
        pipe.transformer = PeftModel.from_pretrained(merged, str(ck))
        run_eval(f"rl_{st}")
        merged = pipe.transformer.unload()


# ------------------------------------------------------------------------------------------ fetch
@app.function(image=modal.Image.debian_slim(), volumes={OUT: out_vol}, timeout=1800)
def pack(name: str) -> bytes:
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:gz") as t:
        t.add(f"{OUT}/{name}", arcname=name, filter=lambda ti: None if "/lora" in ti.name else ti)
    return b.getvalue()


@app.local_entrypoint()
def main(step: str = "sft", name: str = "sft_v1", data: str = "sft_data_v1", n: int = 1600, steps: int = 600,
         eval_every: int = 150, lr: float = 1e-4, eval_seeds: int = 4, rl_run: str = "", rl_step: int = 0):
    if step == "gen":
        gen.remote(data, n)
    elif step == "sft":
        sft.remote(name, data, steps, eval_every, lr, eval_seeds=eval_seeds)
    elif step == "val":
        val.remote(name, data)      # --data = the SFT run whose LoRA to use
    elif step == "val_rl":          # --data = the SFT run, --rl-run / --rl-step = the RL checkpoint
        val_rl.remote(name, data, rl_run, rl_step)
    elif step == "val_one":         # --data = the run whose lora/ to use, saved as <name>/<data>
        val_one.remote(name, data, data)
    elif step == "val_nodir":       # --data = SFT run, --rl-run = SFT+RL run; RL-only run = check_v1
        val_nodir.remote(name, "check_v1", data, rl_run)
    if step in ("sft", "val", "val_rl", "val_one", "val_nodir", "fetch"):
        dst = ROOT / "runs"
        with tarfile.open(fileobj=io.BytesIO(pack.remote(name)), mode="r:gz") as t:
            t.extractall(dst, filter="data")
        print(f"-> {dst / name}")
