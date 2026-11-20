"""B4: LGTM (arXiv 2603.24086) on SDXL, as in the paper, on Modal.

Kept from the paper: SDXL base 1.0, 1024x1024, DDIM with 50 steps, guidance 7.5, and the edit
    mask  m(i,j) = max(0, 1 - d(i,j) / r)     d = distance from the light point, in latent pixels
    edit  z[c]  <- z[c] * (1 + s * m)         on latent channel c, mask on the LIGHT side
The paper's equation has no s (i.e. s = 1). At s = 1 SDXL turns the boosted area into noise blobs
(we saw this at radius 1.0, 0.5 and 0.25), so --strength scales the mask; Adithya's sweep found
s = 0.2 gives no blobs. Radius and strength are not given in the paper.
The paper calls the channel "channel 1" of 4 and writes it z_T^1. In math notation channels count
from 1, so that is index 0 here. The "probe" step repeats the paper's channel test so you can check
which index really changes brightness before the final run.

Kept consistent with our other baselines: seed 1000, the 96 test prompts in
data/prompts/flow_grpo/test_metadata.jsonl, files named <prompt_id>_s1000.png, a paired "base" set
(same prompt and seed, no LGTM), light point at the middle of the left/right edge.
The paper does not give the mask radius; --radius sets it as a fraction of the image width (default 1.0).

Run from the repo root:
  modal run sundial/baselines/modal_lgtm_sdxl.py --step probe
  modal run --detach sundial/baselines/modal_lgtm_sdxl.py --step final --channel 0              (1024, as in the paper)
  modal run --detach sundial/baselines/modal_lgtm_sdxl.py --step final --channel 0 --size 512   (to match our SD3.5 runs)
  modal run --detach sundial/baselines/modal_lgtm_sdxl.py --step final --channel 0 --radius 0.25 --strength 0.2
Final outputs go to lgtm_sdxl/final/b4_sdxl<size>_base and b4_sdxl<size>_r<radius>_s<strength>_lgtm.
Base images do not depend on the radius, so they are shared and skipped if they already exist.
then download:  modal volume get sundial-baselines lgtm_sdxl runs/ --force
Outputs on the "sundial-baselines" volume under lgtm_sdxl/<step>/.
"""
import json
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
VOL = "/vol"
CACHE = "/cache"

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SIZE, STEPS, GUIDANCE = 1024, 50, 7.5      # the paper's SDXL settings (SIZE is the default; --size 512 also works)
SEED = 1000
PROBE_ALPHAS = (0.5, 2.0)
TEST_FILE = "data/prompts/flow_grpo/test_metadata.jsonl"

app = modal.App("sundial-lgtm-sdxl")
vol = modal.Volume.from_name("sundial-baselines", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("diffusers==0.32.2", "transformers==4.47.1", "accelerate==1.2.1", "sentencepiece==0.2.0",
                 "protobuf==5.29.2", "huggingface_hub", "numpy", "pillow")
    .env({"HF_HOME": f"{CACHE}/hf"})
)


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def probe_prompts(rows):
    """The same 3 sunny, no-direction TRAINING prompts as the SD3.5 probe."""
    pool = [r for r in rows if r["split"] == "train_no_direction" and len(r["objects"]) == 1]
    out, seen = [], set()
    for r in pool:
        if r["objects"][0] not in seen:
            out.append(r)
            seen.add(r["objects"][0])
        if len(out) == 3:
            break
    return out


# ------------------------------------------------------------------ helpers (run inside the container)

def load_pipe():
    import torch
    from diffusers import DDIMScheduler, StableDiffusionXLPipeline
    pipe = StableDiffusionXLPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    cache.commit()
    return pipe


def start_noise(seed, dtype, size=SIZE):
    """The exact starting noise the SDXL pipeline would draw for this seed (CPU generator)."""
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    g = torch.Generator("cpu").manual_seed(int(seed))
    return randn_tensor((1, 4, size // 8, size // 8), generator=g, device=torch.device("cuda"), dtype=dtype)


def light_mask(direction, size=SIZE, radius_frac=1.0, light_y=0.5):
    """LGTM's Eq. 3 at latent resolution; light point at the middle of the left or right edge."""
    import torch
    n = size // 8
    ys, xs = torch.meshgrid(torch.arange(n, dtype=torch.float32), torch.arange(n, dtype=torch.float32), indexing="ij")
    px = 0.0 if direction == "left" else n - 1.0
    d = torch.sqrt((xs - px) ** 2 + (ys - light_y * (n - 1)) ** 2)
    return torch.clamp(1 - d / (radius_frac * n), min=0.0)


def lgtm_noise(z, channel, mask, strength=1.0):
    """LGTM's Eq. 4 with a strength s: z[c] <- z[c] * (1 + s * m), mask on the light side (s = 1 is the paper)."""
    z = z.clone()
    z[:, channel] = z[:, channel] * (1 + strength * mask.to(device=z.device, dtype=z.dtype))
    return z


def make(pipe, prompt, latents=None, generator=None, size=SIZE):
    return pipe(prompt=prompt, num_inference_steps=STEPS, guidance_scale=GUIDANCE, height=size, width=size,
                latents=latents, generator=generator).images[0]


def stats(img):
    import numpy as np
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    w = lum.shape[1] // 2
    return dict(brightness=float(lum.mean()), r=float(a[..., 0].mean()), g=float(a[..., 1].mean()),
                b=float(a[..., 2].mean()), left_minus_right=float(lum[:, :w].mean() - lum[:, w:].mean()))


def sheet(rows_of_images, row_labels, col_labels, thumb=200):
    from PIL import Image, ImageDraw
    pad_l, pad_t = 110, 22
    canvas = Image.new("RGB", (pad_l + thumb * len(col_labels), pad_t + thumb * len(rows_of_images)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, c in enumerate(col_labels):
        draw.text((pad_l + j * thumb + 4, 4), c, fill="black")
    for i, (imgs, lab) in enumerate(zip(rows_of_images, row_labels)):
        draw.text((4, pad_t + i * thumb + thumb // 2 - 6), lab, fill="black")
        for j, im in enumerate(imgs):
            canvas.paste(im.resize((thumb, thumb)), (pad_l + j * thumb, pad_t + i * thumb))
    return canvas


# ------------------------------------------------------------------ steps (GPU)

@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface")], timeout=2 * 3600)
def run_probe(rows: list):
    """The paper's channel test on SDXL's 4 channels: which one changes global brightness?"""
    import numpy as np
    import torch
    out = Path(VOL) / "lgtm_sdxl" / "probe"
    out.mkdir(parents=True, exist_ok=True)
    pipe = load_pipe()
    dtype = pipe.unet.dtype

    p0 = rows[0]["prompt"]
    a = np.asarray(make(pipe, p0, generator=torch.Generator("cpu").manual_seed(SEED)), dtype=np.float32)
    b = np.asarray(make(pipe, p0, latents=start_noise(SEED, dtype)), dtype=np.float32)
    check = float(np.abs(a - b).max())
    print(f"sanity check: max pixel difference, pipeline noise vs our noise = {check:.1f} (0 = identical)", flush=True)

    table = []
    for r in rows:
        z = start_noise(SEED, dtype)
        base = make(pipe, r["prompt"], latents=z)
        b0 = stats(base)
        grid = []
        for c in range(4):
            imgs = []
            for alpha in PROBE_ALPHAS:
                zc = z.clone()
                zc[:, c] = zc[:, c] * alpha
                im = make(pipe, r["prompt"], latents=zc)
                st = stats(im)
                table.append(dict(prompt_id=r["id"], channel=c, alpha=alpha,
                                  d_brightness=round(st["brightness"] - b0["brightness"], 2),
                                  d_r=round(st["r"] - b0["r"], 2), d_g=round(st["g"] - b0["g"], 2),
                                  d_b=round(st["b"] - b0["b"], 2)))
                imgs.append(im)
            grid.append([imgs[0], base, imgs[1]])
            print(f"  {r['id']} channel {c} done", flush=True)
        sheet(grid, [f"index {c}" for c in range(4)],
              [f"x{PROBE_ALPHAS[0]}", "base", f"x{PROBE_ALPHAS[1]}"]).save(out / f"grid_{r['id']}.png")
        vol.commit()

    lines = ["index  alpha  d_brightness  d_R    d_G    d_B   (averaged over prompts; index 0 = the paper's 'channel 1')"]
    for c in range(4):
        for alpha in PROBE_ALPHAS:
            ts = [t for t in table if t["channel"] == c and t["alpha"] == alpha]
            avg = lambda k: sum(x[k] for x in ts) / len(ts)
            lines.append(f"{c:>5}  {alpha:>5}  {avg('d_brightness'):>12.1f}  {avg('d_r'):>5.1f}  {avg('d_g'):>5.1f}  {avg('d_b'):>5.1f}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(f"sanity max pixel diff: {check:.1f}\n\n" + text + "\n")
    (out / "probe.json").write_text(json.dumps(dict(sanity_max_pixel_diff=check, rows=table), indent=1))
    vol.commit()
    print(text, flush=True)


@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface")], timeout=3 * 3600)
def run_final(rows: list, channel: int, size: int = SIZE, radius: float = 1.0, strength: float = 1.0):
    """Every test prompt, seed 1000, base and LGTM. Files: <prompt_id>_s1000.png."""
    pipe = load_pipe()
    dtype = pipe.unet.dtype
    settings = dict(model=MODEL_ID, scheduler="DDIM", channel_index=channel, strength=strength, mask_side="light",
                                radius=radius, light_y=0.5, seed=SEED, size=size, steps=STEPS, guidance=GUIDANCE)
    for method in ("base", "lgtm"):
        d = Path(VOL) / "lgtm_sdxl" / "final" / (f"b4_sdxl{size}_{method}" if method == "base" else f"b4_sdxl{size}_r{radius}_s{strength}_{method}")
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "settings.json").write_text(json.dumps(dict(settings, method=method), indent=1))
    for k, r in enumerate(rows):
        z = start_noise(SEED, dtype, size)
        name = f"{r['id']}_s{SEED}"
        for method in ("base", "lgtm"):
            d = Path(VOL) / "lgtm_sdxl" / "final" / (f"b4_sdxl{size}_{method}" if method == "base" else f"b4_sdxl{size}_r{radius}_s{strength}_{method}")
            if (d / "images" / f"{name}.png").exists():
                continue
            lat = z if method == "base" else lgtm_noise(z, channel, light_mask(r["direction"], size, radius_frac=radius), strength)
            make(pipe, r["prompt"], latents=lat, size=size).save(d / "images" / f"{name}.png")
            with (d / "manifest.jsonl").open("a") as f:
                f.write(json.dumps(dict(r, image_id=name, method=method, seed=SEED,
                                        base_prompt_id=r["id"], seed_index=0)) + "\n")
        if (k + 1) % 8 == 0 or k + 1 == len(rows):
            vol.commit()
            print(f"  {k + 1}/{len(rows)} prompts done", flush=True)


@app.local_entrypoint()
def main(step: str = "probe", channel: int = 0, size: int = SIZE, radius: float = 1.0, strength: float = 1.0):
    if step == "probe":
        rows = probe_prompts(load_jsonl(ROOT / "data/prompts/prompts.jsonl"))
        print("probe prompts:", [r["prompt"] for r in rows])
        run_probe.remote(rows)
    elif step == "final":
        rows = load_jsonl(ROOT / TEST_FILE)
        print(f"final: {len(rows)} test prompts x seed {SEED} x (base, lgtm) on SDXL at {size}x{size}; channel index {channel}; radius {radius}; strength {strength}")
        run_final.remote(rows, channel, size, radius, strength)
    else:
        raise SystemExit("step must be probe or final")
    print("done. Download with: modal volume get sundial-baselines lgtm_sdxl runs/ --force")