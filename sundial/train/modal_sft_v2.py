"""Train/evaluate the supplied SFT v2 dataset on Modal.

Run detached from the repository root:
  modal run --detach sundial/train/modal_sft_v2.py
  modal run sundial/train/modal_sft_v2.py --step fetch
  modal run --detach sundial/train/modal_sft_v2.py --step eval_report   # the 27 Nov report's evaluation
  modal run sundial/train/modal_sft_v2.py --step fetch_report           # download + analyse it again
  modal run --detach sundial/train/modal_sft_v2.py --step resume --steps 1200   # continue step_00600 -> 1200

The run stores its checkpoints, paired validation images, SSIS outputs, PickScores and log on the
`sundial-train` Modal volume at /out/sft_v2. Fetch downloads those artifacts to runs/sft_v2/.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
import time
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
REMOTE = "/root/sundial_repo"
OUT, CACHE = "/out", "/cache"
DATA = "/root/sft_dataset/sft_dataset"
MODEL = "stabilityai/stable-diffusion-3.5-medium"
MAX_SEQ = 128
SAMPLER = dict(num_inference_steps=40, guidance_scale=4.5, height=512, width=512, noise_level=0)
TAU = 0.15
EVAL_SEED = 1000
SAVE_EVERY = 300  # save the LoRA and evaluate every SAVE_EVERY steps and at the end
LGTM = dict(channel=7, strength=1.0, radius=0.25, shape="point")
A100_80GB_USD_PER_SEC = 0.000694  # Modal published on-demand GPU rate; logged as GPU-only estimate.

app = modal.App("sundial-sft-v2")
out_vol = modal.Volume.from_name("sundial-train", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)
ignore = ["**/__pycache__/**", "**/.git/**", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.40.0", "accelerate==1.4.0", "diffusers==0.33.1", "peft==0.10.0",
                 "numpy==1.26.4", "pillow==10.4.0", "tqdm==4.67.1", "wandb==0.18.7",
                 "huggingface-hub==0.29.1", "tokenizers==0.19.1", "sentencepiece", "protobuf", "absl-py",
                 "ml_collections", "scipy==1.15.2", "modal==1.6.4")
    .env({"HF_HOME": f"{CACHE}/hf", "PYTHONUNBUFFERED": "1",
          "PYTHONPATH": f"{REMOTE}:{REMOTE}/third_party/flow_grpo"})
    .add_local_dir(ROOT / "third_party/flow_grpo", f"{REMOTE}/third_party/flow_grpo", ignore=ignore)
    .add_local_dir(ROOT / "sundial", f"{REMOTE}/sundial", ignore=ignore)
    .add_local_dir(ROOT / "data/prompts", f"{REMOTE}/data/prompts")
    .add_local_dir(ROOT / "runs/sft_v2/dataset", "/root/sft_dataset")
)
GPU = dict(image=image, gpu="A100-80GB", volumes={OUT: out_vol, CACHE: cache}, timeout=24 * 3600,
           secrets=[modal.Secret.from_name(os.environ.get("SUNDIAL_HF_SECRET", "huggingface"))])


def _read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _report(run: Path) -> None:
    """Summarize evaluation metrics and choose the best saved LoRA checkpoint."""
    evaluations = []
    base = json.loads((run / "eval/base/metrics.json").read_text())
    evaluations.append({"checkpoint": "untrained", **base})
    checkpoints = sorted((run / "eval").glob("step_*/metrics.json"))
    for path in checkpoints:
        metrics = json.loads(path.read_text())
        evaluations.append({"checkpoint": path.parent.name, **metrics})
    if not checkpoints:
        raise FileNotFoundError(f"no saved checkpoint evaluations found under {run / 'eval'}")
    best = max(evaluations[1:], key=lambda row: (row["pct_correct_side"], -row["pct_wrong_side"]))
    summary = {"selection_metric": "pct_correct_side; tie-break: lower pct_wrong_side",
               "best_checkpoint": best["checkpoint"], "evaluations": evaluations}
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = ["checkpoint", "pct_correct_side", "pct_wrong_side", "pct_no_clear_side", "pct_no_shadow",
               "correct_among_sideways_pct", "pickscore_mean"]
    lines = ["# SFT v2 validation results", "", "Side percentages use the 192 directed prompts. "
             "PickScore mean uses all 240 prompts, scoring object and scene content.", "",
             "| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in evaluations:
        vals = [row["checkpoint"]] + [f"{row[c]:.2f}" if row[c] is not None else "" for c in columns[1:]]
        lines.append("| " + " | ".join(vals) + " |")
    lines += ["", f"Best checkpoint: **{best['checkpoint']}** "
              f"({best['pct_correct_side']:.2f}% correct; {best['pct_wrong_side']:.2f}% wrong).", ""]
    (run / "report.md").write_text("\n".join(lines))


def _pipeline():
    import torch
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    pipe.vae.to(dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _embed(pipe, prompts):
    import torch
    from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
    with torch.no_grad():
        pe, pp = encode_prompt([pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3],
                               [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3], prompts, MAX_SEQ)
    return pe.to("cuda"), pp.to("cuda")


def _generate(pipe, rows, seeds, embeds=None, batch=16):
    import numpy as np
    import torch
    from PIL import Image
    from diffusers.utils.torch_utils import randn_tensor
    from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
    from sundial.baselines.lgtm import apply_lgtm
    prompts = [row["prompt"] for row in rows]
    negative, negative_pooled = _embed(pipe, [""])
    images = []
    for start in range(0, len(prompts), batch):
        stop = min(start + batch, len(prompts))
        pe, pp = embeds(start, stop) if embeds else _embed(pipe, prompts[start:stop])
        noise = []
        for row, seed in zip(rows[start:stop], seeds[start:stop]):
            z = randn_tensor((1, pipe.transformer.config.in_channels, SAMPLER["height"] // 8,
                              SAMPLER["width"] // 8),
                             generator=torch.Generator("cpu").manual_seed(int(seed)),
                             device=torch.device("cuda"), dtype=pe.dtype)
            noise.append(apply_lgtm(z, row.get("direction"), LGTM["channel"], LGTM["radius"],
                                    LGTM["shape"], LGTM["strength"]))
        noise = torch.cat(noise)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tensors, _, _ = pipeline_with_logprob(
                pipe, prompt_embeds=pe, pooled_prompt_embeds=pp,
                negative_prompt_embeds=negative.repeat(stop - start, 1, 1),
                negative_pooled_prompt_embeds=negative_pooled.repeat(stop - start, 1),
                latents=noise, output_type="pt", **SAMPLER)
        for tensor in tensors:
            pixels = (tensor.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            images.append(Image.fromarray(pixels))
    return images


def _png(image):
    b = io.BytesIO()
    image.save(b, format="PNG")
    return b.getvalue()


def _ssis():
    return modal.Cls.from_name("sundial-verifier", "SSISService")()


def _evaluate(pipe, rows, folder, pickscore, embeds=None):
    """Generate and score one fixed-seed validation set; persist all per-image outputs."""
    from sundial.reward.direction import TAU, measured_offset, r_dir
    from sundial.reward.preference import scoring_text

    folder = Path(folder)
    images_dir = folder / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    images = _generate(pipe, rows, [EVAL_SEED] * len(rows), embeds=embeds)
    scorer = pickscore
    texts = [scoring_text(r["objects"], r.get("scene")) for r in rows]
    picks = [value for i in range(0, len(images), 32)
             for value in scorer(images[i:i + 32], texts[i:i + 32], batch_size=16)]
    service = _ssis()
    detections = [value for i in range(0, len(images), 32)
                  for value in service.detect.remote([_png(im) for im in images[i:i + 32]])]

    manifest, pair_rows, score_rows = [], [], []
    categories = {"correct": 0, "wrong": 0, "no_clear_side": 0, "no_shadow": 0}
    direction_count = 0
    nodir_shadow_found = 0
    for i, (row, im, detection, raw_pick) in enumerate(zip(rows, images, detections, picks)):
        image_id = f"img_{i:04d}"
        relpath = f"images/{image_id}.png"
        im.save(folder / relpath)
        offset = measured_offset(detection["pairs"], detection["mirror_pairs"], detection["hw"][1])
        direction = row.get("direction")
        bucket = "not_applicable"
        if direction in ("left", "right"):
            direction_count += 1
            if offset is None:
                bucket = "no_shadow"
            elif abs(offset) < TAU:
                bucket = "no_clear_side"
            elif r_dir(offset, direction) > 0:
                bucket = "correct"
            else:
                bucket = "wrong"
            categories[bucket] += 1
        elif offset is not None:
            nodir_shadow_found += 1
        manifest.append({"image_id": image_id, "id": row["id"], "prompt": row["prompt"],
                         "prompt_original": row.get("prompt_original", row["prompt"]),
                         "direction": direction, "path": relpath, "seed": EVAL_SEED,
                         "pickscore_text": texts[i], "pickscore": raw_pick})
        pair_rows.append({"image_id": image_id, **detection})
        score_rows.append({"image_id": image_id, "direction": direction, "offset": offset,
                           "side_result": bucket, "pickscore": raw_pick})

    directed_sideways = categories["correct"] + categories["wrong"]
    metrics = {
        "n_prompts": len(rows), "n_direction": direction_count,
        "n_no_direction": len(rows) - direction_count,
        "pct_correct_side": 100 * categories["correct"] / direction_count,
        "pct_wrong_side": 100 * categories["wrong"] / direction_count,
        "pct_no_clear_side": 100 * categories["no_clear_side"] / direction_count,
        "pct_no_shadow": 100 * categories["no_shadow"] / direction_count,
        "correct_among_sideways_pct": 100 * categories["correct"] / directed_sideways if directed_sideways else None,
        "n_correct": categories["correct"], "n_wrong": categories["wrong"],
        "n_no_clear_side": categories["no_clear_side"], "n_no_shadow": categories["no_shadow"],
        "nodir_with_detected_shadow": nodir_shadow_found,
        "pickscore_mean": sum(picks) / len(picks), "pickscore_n": len(picks),
    }
    _write(folder / "manifest.jsonl", manifest)
    _write(folder / "pairs.jsonl", pair_rows)
    _write(folder / "scores.jsonl", score_rows)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def _encode_training(pipe, rows, dataset):
    """VAE latents and text embeddings for every training row (the manifest already includes mirror copies)."""
    import numpy as np
    import torch
    from PIL import Image
    latents, prompt_embeds, pooled_embeds = [], [], []
    for start in range(0, len(rows), 16):
        chunk = rows[start:start + 16]
        ims = [Image.open(dataset / row["file"]).convert("RGB") for row in chunk]
        pixels = torch.stack([torch.from_numpy(np.asarray(im)).permute(2, 0, 1) for im in ims])
        pixels = (pixels.float().cuda() / 127.5) - 1.0
        with torch.no_grad():
            z = pipe.vae.encode(pixels).latent_dist.sample()
        latents.append(((z - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(torch.bfloat16))
        pe, pp = _embed(pipe, [row["prompt"] for row in chunk])
        prompt_embeds.append(pe.to(torch.bfloat16))
        pooled_embeds.append(pp.to(torch.bfloat16))
        if (start + len(chunk)) % 128 < 16 or start + len(chunk) == len(rows):
            print(f"[sft_v2] encoded {start + len(chunk)}/{len(rows)} training images", flush=True)
    return torch.cat(latents), torch.cat(prompt_embeds), torch.cat(pooled_embeds)


def _train_steps(transformer, params, optimizer, data, first, last, batch, log, started, on_save):
    """Flow-matching LoRA steps first..last (inclusive); on_save(step, loss) every SAVE_EVERY steps and at last."""
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.training_utils import compute_density_for_timestep_sampling
    latents, prompt_embeds, pooled_embeds = data
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL, subfolder="scheduler")
    all_timesteps, all_sigmas = scheduler.timesteps.cuda(), scheduler.sigmas.cuda()
    order = []
    for step in range(first, last + 1):
        transformer.train()
        if len(order) < batch:
            order += torch.randperm(len(latents)).tolist()
        indices, order = order[:batch], order[batch:]
        z, pe, pp = latents[indices], prompt_embeds[indices], pooled_embeds[indices]
        noise = torch.randn_like(z)
        density = compute_density_for_timestep_sampling("logit_normal", batch, logit_mean=0.0, logit_std=1.0)
        ts = (density * scheduler.config.num_train_timesteps).long()
        timestep = all_timesteps[ts]
        sigma = all_sigmas[ts].view(-1, 1, 1, 1).to(z.dtype)
        noisy = (1 - sigma) * z + sigma * noise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = transformer(hidden_states=noisy, timestep=timestep, encoder_hidden_states=pe,
                                     pooled_projections=pp, return_dict=False)[0]
        loss = ((prediction.float() - (noise - z).float()) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        latest = float(loss.item())
        log.write(json.dumps({"event": "train", "step": step, "loss": latest,
                              "gpu_cost_usd_estimate": (time.time() - started) * A100_80GB_USD_PER_SEC}) + "\n")
        if step % 25 == 0:
            print(f"[sft_v2] step {step}/{last} loss {latest:.5f}", flush=True)
        if step % SAVE_EVERY == 0 or step == last:
            transformer.eval()
            on_save(step, latest)


@app.function(**GPU)
def resume_train(start: str = "step_00600", steps: int = 1200, batch: int = 8, lr: float = 1e-4, seed: int = 0):
    """Continue the LoRA from checkpoints/<start> to `steps` total, with a fresh AdamW (the first run saved no
    optimizer state). Never deletes the run folder. Saves the LoRA and optimizer state every SAVE_EVERY steps,
    then runs the report-style evaluation on the new checkpoints in this same container."""
    import gc
    import torch
    new_tags = _resume(start, steps, batch, lr, seed)   # training memory is freed when it returns
    gc.collect()
    torch.cuda.empty_cache()
    eval_report.local(new_tags)


def _resume(start, steps, batch, lr, seed):
    import random
    import torch
    from peft import PeftModel
    first = int(start.split("_")[1]) + 1
    if steps < first:
        raise ValueError(f"steps={steps} is not past {start}")
    run = Path(OUT) / "sft_v2"
    src = run / "checkpoints" / start / "lora"
    if not (src / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(src)
    new_tags = [f"step_{s:05d}" for s in range(first, steps + 1) if s % SAVE_EVERY == 0 or s == steps]
    clash = [t for t in new_tags if (run / "checkpoints" / t).exists()]
    if clash:
        raise FileExistsError(f"checkpoints already exist, not overwriting: {clash}")
    started = time.time()
    torch.manual_seed(seed + first)   # new noise/order for the continued steps
    random.seed(seed + first)
    dataset = Path(DATA)
    rows = _read(dataset / "sft_manifest.jsonl")
    if len(rows) != 1282:
        raise ValueError(f"expected 1,282 dataset rows, got {len(rows)}")
    (run / "settings_resume.json").write_text(json.dumps({
        "resumed_from": start, "first_step": first, "steps": steps, "batch": batch, "lr": lr,
        "torch_seed": seed + first, "optimizer": "fresh AdamW (no saved state from the first run)",
        "new_checkpoints": new_tags}, indent=2) + "\n")
    pipe = _pipeline()
    data = _encode_training(pipe, rows, dataset)
    pipe.transformer.requires_grad_(False)
    transformer = PeftModel.from_pretrained(pipe.transformer, str(src), is_trainable=True)
    params = [p for p in transformer.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    print(f"[sft_v2] resumed {start}: {sum(p.numel() for p in params):,} trainable params", flush=True)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    log = (run / "train_log_resume.jsonl").open("a", buffering=1)

    def on_save(step, loss):
        ckpt = run / "checkpoints" / f"step_{step:05d}"
        (ckpt / "lora").mkdir(parents=True, exist_ok=True)
        transformer.save_pretrained(str(ckpt / "lora"))
        torch.save(optimizer.state_dict(), ckpt / "optimizer.pt")
        log.write(json.dumps({"event": "checkpoint", "step": step, "loss": loss}) + "\n")
        out_vol.commit()
        print(f"[sft_v2] saved step {step}", flush=True)

    _train_steps(transformer, params, optimizer, data, first, steps, batch, log, started, on_save)
    log.write(json.dumps({"event": "complete", "step": steps, "elapsed_seconds": time.time() - started,
                          "gpu_cost_usd_estimate": (time.time() - started) * A100_80GB_USD_PER_SEC}) + "\n")
    log.close()
    out_vol.commit()
    return new_tags


@app.function(**GPU)
def train_and_evaluate(steps: int = 600, batch: int = 8, lr: float = 1e-4, seed: int = 0):
    import random
    import shutil
    import torch
    from peft import LoraConfig, get_peft_model
    from sundial.reward.preference import PickScorer

    started = time.time()
    torch.manual_seed(seed)
    random.seed(seed)
    dataset = Path(DATA)
    manifest_path = dataset / "sft_manifest.jsonl"
    rows = _read(manifest_path)
    if len(rows) != 1282:
        raise ValueError(f"expected 1,282 dataset rows, got {len(rows)}")
    missing = [row["file"] for row in rows if not (dataset / row["file"]).is_file()]
    if missing:
        raise FileNotFoundError(f"missing dataset image(s): {missing[:5]}")
    val_rows = _read(f"{REMOTE}/data/prompts/val.jsonl")
    if len(val_rows) != 240 or sum(r.get("direction") in ("left", "right") for r in val_rows) != 192:
        raise ValueError(f"unexpected validation prompt mix: {len(val_rows)} rows")
    from sundial.baselines.lgtm import strip_direction_clause
    val_rows = sorted(val_rows, key=lambda row: row["id"])
    val_rows = [{**row, "prompt_original": row["prompt"], "prompt": strip_direction_clause(row["prompt"])}
                for row in val_rows]
    run = Path(OUT) / "sft_v2"
    # A restarted run must not mix old sampler outputs/checkpoints with the final eval configuration.
    shutil.rmtree(run, ignore_errors=True)
    run.mkdir(parents=True, exist_ok=True)
    (run / "settings.json").write_text(json.dumps({
        "model": MODEL, "dataset": "sft_dataset_v2.zip", "dataset_rows": len(rows),
        "mirrored_copies": "used as supplied; no extra mirroring or relabeling",
        "precision": "bf16", "steps": steps, "save_every": SAVE_EVERY, "batch": batch, "lr": lr,
        "seed": seed, "lora": {"r": 32, "alpha": 64, "init_lora_weights": "gaussian",
                               "target_modules": ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj",
                                                  "attn.to_add_out", "attn.to_k", "attn.to_out.0",
                                                  "attn.to_q", "attn.to_v"]},
        "evaluation_prompts": len(val_rows), "directed_prompts": 192, "nodir_prompts": 48,
        "evaluation_seed": EVAL_SEED, "sampler": SAMPLER, "side_clear_threshold": TAU,
        "lgtm": {**LGTM, "mask_side": "requested light side", "direction_text_removed": True},
        "pickscore_text": "sundial.reward.preference.scoring_text(objects, scene)",
        "gpu_rate_usd_per_second": A100_80GB_USD_PER_SEC,
        "cost_is_gpu_only_estimate": True,
    }, indent=2) + "\n")
    out_vol.commit()

    print(f"[sft_v2] {len(rows)} examples; val={len(val_rows)} (192 directed, 48 no-direction)", flush=True)
    pipe = _pipeline()
    val_embeds = _embed(pipe, [r["prompt"] for r in val_rows])
    get_val_embeds = lambda a, b: (val_embeds[0][a:b], val_embeds[1][a:b])
    pickscore = PickScorer("cuda")
    log_path = run / "train_log.jsonl"
    log = log_path.open("a", buffering=1)

    def evaluate(tag, step, loss=None):
        eval_started = time.time()
        metric = _evaluate(pipe, val_rows, run / "eval" / tag, pickscore, embeds=get_val_embeds)
        record = {"event": "evaluation", "step": step, "loss": loss, "eval_seconds": time.time() - eval_started,
                  "metrics": metric, "gpu_cost_usd_estimate": (time.time() - started) * A100_80GB_USD_PER_SEC}
        log.write(json.dumps(record) + "\n")
        out_vol.commit()
        print(f"[sft_v2] step {step}: {json.dumps(metric, sort_keys=True)}", flush=True)
        return record

    # Generate and score the untuned model exactly once; seeds match every LoRA evaluation.
    evaluate("base", 0)
    val_embeds = (val_embeds[0].to(torch.bfloat16), val_embeds[1].to(torch.bfloat16))

    latents, prompt_embeds, pooled_embeds = _encode_training(pipe, rows, dataset)

    transformer = pipe.transformer
    transformer.requires_grad_(False)
    transformer = get_peft_model(transformer, LoraConfig(r=32, lora_alpha=64, init_lora_weights="gaussian",
        target_modules=["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
                       "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]))
    params = [param for param in transformer.parameters() if param.requires_grad]
    for param in params:
        param.data = param.data.float()
    pipe.transformer = transformer
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def on_save(step, loss):
        tag = f"step_{step:05d}"
        ckpt = run / "checkpoints" / tag / "lora"
        ckpt.mkdir(parents=True, exist_ok=True)
        transformer.save_pretrained(str(ckpt))
        out_vol.commit()
        evaluate(tag, step, loss)

    _train_steps(transformer, params, optimizer, (latents, prompt_embeds, pooled_embeds), 1, steps, batch,
                 log, started, on_save)

    final = {"event": "complete", "step": steps, "elapsed_seconds": time.time() - started,
             "gpu_cost_usd_estimate": (time.time() - started) * A100_80GB_USD_PER_SEC,
             "cost_note": "GPU-only estimate at Modal A100-80GB list rate; CPU/memory and volume charges excluded."}
    log.write(json.dumps(final) + "\n")
    log.close()
    out_vol.commit()
    print(f"[sft_v2] complete: {json.dumps(final)}", flush=True)


# ------------------------------------------------------------------------------------------ report-style eval
# Exactly the evaluation of the 27 Nov experiments report (sundial/train/modal_sft.py val() / val_nodir()):
# full validation prompts WITH the direction words, no LGTM; prompts in file order; seed 1000 + i for the i-th
# prompt with a direction and 2000 + i for the i-th prompt without; one torch.Generator("cuda") per image; text
# embedded per batch of 16. Only PickScore is added. Writes /out/sft_v2/eval_report/<model>/{dir,nodir}/.
REPORT_MODELS = ("untrained", "step_00300", "step_00600", "step_00900", "step_01200")


def _generate_report(pipe, prompts, seeds, batch=16):
    """modal_sft._generate, unchanged: Flow-GRPO's evaluation sampler, one CUDA generator per image."""
    import torch
    from PIL import Image
    from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
    neg_pe, neg_pp = _embed(pipe, [""])
    out = []
    for i in range(0, len(prompts), batch):
        ps, ss = prompts[i:i + batch], seeds[i:i + batch]
        pe, pp = _embed(pipe, ps)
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


def _evaluate_report(pipe, rows, seeds, folder, scorer):
    """Images, SSIS (image + mirror) and PickScore for one prompt set; the analysis is done locally."""
    from sundial.reward.preference import scoring_text
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    ims = _generate_report(pipe, [r["prompt"] for r in rows], seeds)
    texts = [scoring_text(r["objects"], r.get("scene")) for r in rows]
    picks = [v for i in range(0, len(ims), 32) for v in scorer(ims[i:i + 32], texts[i:i + 32], batch_size=16)]
    ssis = _ssis()
    det = [x for i in range(0, len(ims), 32) for x in ssis.detect.remote([_png(im) for im in ims[i:i + 32]])]
    man = []
    for i, (r, im, x, p) in enumerate(zip(rows, ims, det, picks)):
        iid = f"img_{i:04d}"
        im.save(folder / "images" / f"{iid}.png")
        man.append({"image_id": iid, "id": r["id"], "prompt": r["prompt"], "direction": r.get("direction"),
                    "phrasing": r.get("phrasing"), "n_objects": r.get("n_objects"), "block": r.get("block"),
                    "seed": seeds[i], "path": f"images/{iid}.png", "pickscore_text": texts[i], "pickscore": p,
                    "hw": x["hw"], "pairs": x["pairs"], "mirror_pairs": x["mirror_pairs"]})
    _write(folder / "results.jsonl", man)


@app.function(**GPU)
def eval_report(models: list):
    from peft import PeftModel
    from sundial.reward.preference import PickScorer
    val = _read(f"{REMOTE}/data/prompts/flow_grpo/test_metadata.jsonl")   # = data/prompts/val.jsonl
    directed = [r for r in val if r.get("direction") in ("left", "right")]
    nodir = [r for r in val if not r.get("direction")]
    if (len(directed), len(nodir)) != (192, 48):
        raise ValueError(f"unexpected validation mix {len(directed)} / {len(nodir)}")
    sets = {"dir": (directed, [1000 + i for i in range(len(directed))]),
            "nodir": (nodir, [2000 + i for i in range(len(nodir))])}
    run = Path(OUT) / "sft_v2" / "eval_report"
    pipe = _pipeline()
    scorer = PickScorer("cuda")
    base = pipe.transformer
    for name in models:
        started = time.time()
        if name == "untrained":
            pipe.transformer = base
        else:
            pipe.transformer = PeftModel.from_pretrained(base, str(Path(OUT) / "sft_v2/checkpoints" / name / "lora"))
        pipe.transformer.eval()
        for kind, (rows, seeds) in sets.items():
            _evaluate_report(pipe, rows, seeds, run / name / kind, scorer)
        if name != "untrained":
            base = pipe.transformer.unload()
        secs = time.time() - started
        with (run / "log.jsonl").open("a") as f:
            f.write(json.dumps({"model": name, "seconds": secs,
                                "gpu_cost_usd_estimate": secs * A100_80GB_USD_PER_SEC}) + "\n")
        out_vol.commit()
        print(f"[eval_report] {name} done in {secs / 60:.1f} min", flush=True)


@app.function(image=modal.Image.debian_slim(), volumes={OUT: out_vol}, timeout=3600)
def pack(sub: str = "") -> bytes:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        archive.add(f"{OUT}/sft_v2" + (f"/{sub}" if sub else ""), arcname="sft_v2" + (f"/{sub}" if sub else ""))
    return payload.getvalue()


@app.local_entrypoint()
def main(step: str = "train", steps: int = 600, batch: int = 8, lr: float = 1e-4, start: str = "step_00600"):
    if step == "train":
        train_and_evaluate.remote(steps=steps, batch=batch, lr=lr)
    elif step == "resume":
        resume_train.remote(start=start, steps=steps, batch=batch, lr=lr)
    elif step == "fetch":
        destination = ROOT / "runs"
        destination.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(pack.remote()), mode="r:gz") as archive:
            archive.extractall(destination, filter="data")
        _report(destination / "sft_v2")
        print(f"artifacts and report -> {destination / 'sft_v2'}")
    elif step in ("eval_report", "fetch_report"):
        if step == "eval_report":
            eval_report.remote(list(REPORT_MODELS[:3]))
        destination = ROOT / "runs"
        with tarfile.open(fileobj=io.BytesIO(pack.remote("eval_report")), mode="r:gz") as archive:
            archive.extractall(destination, filter="data")
        import sys
        sys.path.insert(0, str(ROOT))
        from sundial.train.report_eval import write_report
        out = write_report(destination / "sft_v2" / "eval_report", list(REPORT_MODELS))
        print(f"report-style evaluation -> {out}")
    else:
        raise SystemExit("--step must be train, resume, fetch, eval_report or fetch_report")
