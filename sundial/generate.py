"""Image generation with SD3.5-Medium, in two stages so it fits on an 8 GB GPU. Needs the sundial-train env.

WHY TWO STAGES
SD3.5-Medium has two parts that matter for memory:
  - three text encoders that turn the prompt into numbers ("embeddings"). The biggest, T5-XXL,
    alone needs about 9.5 GB in half precision: more than an 8 GB GPU has.
  - the image model itself (2.5B parameters, about 5 GB in half precision) plus the decoder (VAE).
They never need to be in memory at the same time. So:
  Stage 1  load only the text encoders (on the CPU if the GPU is small), turn every prompt into
           embeddings, then unload the encoders.
  Stage 2  load only the image model and decoder on the GPU, and generate from the embeddings.
This is the same model and the same computation as the normal pipeline, just split in time. It is
NOT the same as dropping T5 (a common memory trick that changes the images, which we avoid).

Costs: stage 1 puts about 6 GB on the GPU and about 5 GB in RAM (T5 is split by layers; see
encode_prompts). Stage 2 needs about 7 GB of GPU memory.

Each image gets its own seeded random generator, so an image depends only on (prompt, seed).
Image ids are hashes of (run, prompt id, seed): file names never reveal the prompt or direction.
"""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
SDXL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_VAE_ID = "madebyollin/sdxl-vae-fp16-fix"  # SDXL's own decoder gives black images in float16
EMBEDDING_KEYS = ("prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds", "negative_pooled_prompt_embeds")


def image_id(run_tag: str, prompt_id: str, seed: int) -> str:
    return hashlib.sha1(f"{run_tag}|{prompt_id}|{seed}".encode()).hexdigest()[:12]


def build_jobs(rows: list[dict], seeds: int, base_seed: int, run_tag: str) -> list[dict]:
    """One job per (prompt, seed), carrying the prompt's metadata into the manifest."""
    jobs = []
    for r in rows:
        for k in range(seeds):
            seed = base_seed + k
            jobs.append({"prompt_id": r["id"], "image_id": image_id(run_tag, r["id"], seed), "seed": seed,
                         **{x: r.get(x) for x in ("prompt", "direction", "split", "block", "template", "phrasing",
                                                  "objects", "scene", "setting", "source", "expects_shadow",
                                                  "purpose")}})
    return jobs


def named_jobs(rows: list[dict], seeds: int, base_seed: int) -> list[dict]:
    """One job per (prompt, seed) with a readable image id, <prompt id>_s<seed>, so images from different
    methods on the same prompts and seeds can be matched by file name."""
    keep = ("prompt", "direction", "split", "block", "template", "phrasing", "objects", "scene", "setting",
            "source", "expects_shadow")
    return [{"prompt_id": r["id"], "image_id": f"{r['id']}_s{base_seed + k}", "seed": base_seed + k,
             **{x: r.get(x) for x in keep}}
            for r in rows for k in range(seeds)]


# ------------------------------------------------------------------ GPU code (needs torch + diffusers)

def pick_settings(dtype: str = "auto") -> dict:
    """Number type for both stages: bfloat16 on RTX 30xx or newer, float16 on older cards."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU found. Generation needs an NVIDIA GPU.")
    props = torch.cuda.get_device_properties(0)
    if dtype == "auto":
        dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return {"gpu": props.name, "gpu_gb": round(props.total_memory / 1e9, 1), "dtype": dtype}


def _torch_dtype(name: str):
    import torch
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def free_ram_gb() -> float | None:
    """Free RAM on Linux/WSL (None elsewhere). Printed so an out-of-RAM crash is easy to spot."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1e6, 1)
    except OSError:
        return None
    return None


def encode_prompts(prompts: list[str], dtype: str, t5_gpu_gb: float = 4.5, batch_size: int = 16,
                   model_id: str = MODEL_ID) -> dict[str, dict]:
    """Stage 1: prompt -> embeddings, for each distinct prompt, kept on the CPU.

    T5-XXL (9.5 GB) is bigger than an 8 GB GPU, so it is split by layers: its first layers go on
    the GPU (up to `t5_gpu_gb`), the rest stay in RAM (about 5 GB), and a forward pass runs the GPU
    layers there and moves the rest to the GPU one layer at a time. Weights are read from disk one
    file at a time, so loading never needs the whole model in RAM twice. The two small CLIP
    encoders (1.7 GB together) go on the GPU. The prompt -> embedding code is diffusers' own.

    Every prompt is padded to the same fixed length (77 tokens for CLIP, 256 for T5), but in bf16 the batch
    size still changes rounding: a prompt encoded alone can give a visibly different image from the same
    prompt in a batch of 16. To reproduce an image exactly, encode the same batches (no --limit or partly finished run). The empty "negative" prompt is encoded once and shared."""
    import torch
    from diffusers import StableDiffusion3Pipeline
    from transformers import T5EncoderModel

    torch_dtype = _torch_dtype(dtype)
    print(f"  loading T5 split across GPU ({t5_gpu_gb} GB) and RAM; free RAM now: {free_ram_gb()} GB", flush=True)
    t5 = T5EncoderModel.from_pretrained(model_id, subfolder="text_encoder_3", torch_dtype=torch_dtype,
                                        device_map="auto", max_memory={0: f"{t5_gpu_gb}GiB", "cpu": "64GiB"})
    print("  loading the CLIP encoders", flush=True)
    pipe = StableDiffusion3Pipeline.from_pretrained(model_id, transformer=None, vae=None, text_encoder_3=t5,
                                                    torch_dtype=torch_dtype)
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    print(f"  loaded; free RAM now: {free_ram_gb()} GB", flush=True)

    def encode(texts):
        embeds, _, pooled, _ = pipe.encode_prompt(prompt=texts, prompt_2=None, prompt_3=None, device="cuda",
                                                  do_classifier_free_guidance=False)
        return embeds.to("cpu"), pooled.to("cpu")

    out = {}
    unique = list(dict.fromkeys(prompts))
    t0 = time.time()
    with torch.no_grad():
        neg, neg_pooled = encode([""])
        for start in range(0, len(unique), batch_size):
            batch = unique[start:start + batch_size]
            embeds, pooled = encode(batch)
            for i, p in enumerate(batch):
                out[p] = {"prompt_embeds": embeds[i:i + 1], "negative_prompt_embeds": neg,
                          "pooled_prompt_embeds": pooled[i:i + 1], "negative_pooled_prompt_embeds": neg_pooled}
            done = start + len(batch)
            per = (time.time() - t0) / done
            print(f"  encoded {done}/{len(unique)} prompts: about {per * (len(unique) - done) / 60:.1f} min left",
                  flush=True)
    del pipe, t5
    gc.collect()
    torch.cuda.empty_cache()
    return out


def load_image_model(dtype: str, offload: bool = False, model_id: str = MODEL_ID):
    """Stage 2: the image model and decoder only (no text encoders)."""
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_id, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None,
        text_encoder_3=None, tokenizer_3=None, torch_dtype=_torch_dtype(dtype))
    if offload:
        pipe.enable_model_cpu_offload()  # only if stage 2 still runs out of memory
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_sdxl(model_id: str = SDXL_ID, dtype: str = "fp16"):
    """SDXL in half precision for an 8 GB GPU: only the part in use sits on the GPU (model CPU offload), and the
    final image is decoded in tiles. DDIM sampler, as in the LGTM paper."""
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionXLPipeline
    vae = AutoencoderKL.from_pretrained(SDXL_VAE_ID, torch_dtype=_torch_dtype(dtype))
    pipe = StableDiffusionXLPipeline.from_pretrained(model_id, vae=vae, torch_dtype=_torch_dtype(dtype),
                                                     variant="fp16", use_safetensors=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def initial_noise(shape: tuple, seed: int, dtype):
    """The starting noise exactly as diffusers makes it for a CPU generator with this seed, so every
    method starts from the same noise. The same seed gives unrelated noise in a different dtype."""
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    return randn_tensor(shape, generator=torch.Generator("cpu").manual_seed(int(seed)),
                        device=torch.device("cpu"), dtype=dtype)


def torch_generator(seed: int, device: str = "cpu"):
    import torch
    return torch.Generator(device).manual_seed(int(seed))


def _to(x, device):
    return x.to(device) if hasattr(x, "to") else x


# ------------------------------------------------------------------ the loop (testable without a GPU)

def generate(pipe, jobs: list[dict], embeddings: dict[str, dict], out_dir: Path, steps: int = 40,
             guidance: float = 4.5, size: int = 512, device: str = "cuda", meta: dict | None = None,
             make_generator=torch_generator, make_latents=None) -> int:
    """Generates one image per job from precomputed embeddings; appends to manifest.jsonl.
    Skips images that already exist, so an interrupted run can be resumed. Returns images written.
    `make_generator` is replaceable so tests can run without torch. `make_latents(job)`, if given,
    supplies the starting noise. An embeddings entry may also be just
    {"prompt": text} for pipelines that encode the prompt themselves (SDXL)."""
    img_dir = Path(out_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (img_dir / f"{j['image_id']}.png").exists()]
    print(f"{len(jobs)} images requested, {len(todo)} to generate", flush=True)
    t0 = time.time()
    for k, j in enumerate(todo):
        emb = {name: _to(v, device) for name, v in embeddings[j["prompt"]].items()}
        t = time.time()
        extra = {} if make_latents is None else {"latents": make_latents(j)}
        image = pipe(**emb, num_inference_steps=steps, guidance_scale=guidance, height=size, width=size,
                     generator=make_generator(j["seed"]), **extra).images[0]
        path = img_dir / f"{j['image_id']}.png"
        image.save(path)
        row = {**j, "path": f"images/{path.name}", "steps": steps, "guidance": guidance, "size": size,
               "sec": round(time.time() - t, 2), **(meta or {})}
        with (Path(out_dir) / "manifest.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if (k + 1) % 10 == 0 or k + 1 == len(todo):
            per = (time.time() - t0) / (k + 1)
            print(f"  [{k + 1}/{len(todo)}] {per:.1f}s per image, about {per * (len(todo) - k - 1) / 60:.0f} min left",
                  flush=True)
    return len(todo)