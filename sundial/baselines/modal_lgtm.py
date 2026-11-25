"""B5: LGTM (light-guided initial noise, arXiv 2603.24086) ported to SD3.5-Medium, on Modal.

LGTM edits the starting noise before generation, no training:
    mask  m(i,j) = max(0, 1 - d(i,j) / r)     d = distance from the light point, in latent pixels
    edit  z[c]  <- z[c] * (1 + s * m)        on the chosen latent channel(s) c; the paper has s = 1
The paper found channel 1 of SDXL's 4 latent channels by scaling one channel at a time and looking.
SD3.5 has 16 channels, so step "probe" repeats that test, step "tune" picks the mask strength, and
step "final" makes the LGTM images. Probe and tune use TRAINING prompts only, so nothing is tuned on
the test set.

Same settings as sundial/generate.py: 512x512, 40 steps, guidance 4.5, bf16, seed -> CPU generator.
The starting noise is drawn exactly as the pipeline draws it (the probe step checks this), so each LGTM image
pairs with the untuned image of the same prompt and seed. Untuned images are a separate experiment:
scripts/baselines/run_untuned.py.

Run from the repo root. The defaults are the final configuration: channel 7, strength 1, radius 0.25, point light,
direction text removed, seed 1000, the 960 test prompts.
  modal run sundial/baselines/modal_lgtm.py --step probe
  modal run sundial/baselines/modal_lgtm.py --step tune --strengths 0.5,1,2
  modal run --detach sundial/baselines/modal_lgtm.py                           (the final images; same as --step final)
The direction text is removed from LGTM's prompt, so the direction comes only from the mask; the manifest keeps the
full prompt as prompt_original. Add --direction-text to keep it.
Add --opposite to put the mask on the side AWAY from the requested light (for channels where a boost
darkens the image: darkening the shadow side instead). Those images go to runs/test_sd35_lgtm_opp.
then download:  modal volume get sundial-baselines runs/test_sd35_lgtm runs/   (probe and tune: lgtm runs/)
Outputs on the "sundial-baselines" volume under lgtm/probe/, lgtm/tune/ and runs/<run>/
(test_sd35_lgtm, or --name; use a new name when you change the settings: a run made with other settings is refused,
existing images are skipped).
"""
import json
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
VOL = "/vol"
CACHE = "/cache"

SIZE, STEPS, GUIDANCE = 512, 40, 4.5
SEED = 1000
PROBE_ALPHAS = (0.5, 2.0)          # the paper's Eq. 2: scale one whole channel by a constant
TEST_FILE = "data/prompts/test.jsonl"

app = modal.App("sundial-lgtm")
vol = modal.Volume.from_name("sundial-baselines", create_if_missing=True)
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("diffusers==0.32.2", "transformers==4.47.1", "accelerate==1.2.1", "sentencepiece==0.2.0",
                 "protobuf==5.29.2", "huggingface_hub", "numpy", "pillow")
    .env({"HF_HOME": f"{CACHE}/hf"})
    .add_local_dir(ROOT / "sundial", "/root/sundial", ignore=["**/__pycache__"])
)


# ------------------------------------------------------------------ prompt choice (runs on the laptop)

def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def probe_prompts(rows):
    """3 sunny single-object TRAINING prompts with no direction (so the words don't fight the noise)."""
    pool = [r for r in rows if r["block"] == "train_nodir_single"]
    out, seen = [], set()
    for r in pool:
        if r["objects"][0] not in seen:
            out.append(r)
            seen.add(r["objects"][0])
        if len(out) == 3:
            break
    return out


def tune_prompts(rows):
    """8 TRAINING prompts with a direction: 4 left, 4 right, different objects."""
    out = []
    for d in ("left", "right"):
        seen = set()
        for r in rows:
            if r["split"] == "train" and r.get("direction") == d and r["objects"][0] not in seen:
                out.append(r)
                seen.add(r["objects"][0])
            if len(seen) == 4:
                break
    return out


# ------------------------------------------------------------------ helpers (run inside the container)

def start_noise(seed, dtype):
    """The exact starting noise the SD3 pipeline would draw for this seed (CPU generator)."""
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    g = torch.Generator("cpu").manual_seed(int(seed))
    return randn_tensor((1, 16, SIZE // 8, SIZE // 8), generator=g, device=torch.device("cuda"), dtype=dtype)


def light_mask(direction, radius_frac, light_y, n=SIZE // 8):
    """LGTM's Eq. 3 at latent resolution: 1 at the light point, falling linearly to 0 at radius r.
    The light point is on the left or right edge, at height light_y (0 = top, 0.5 = middle)."""
    import torch
    ys, xs = torch.meshgrid(torch.arange(n, dtype=torch.float32), torch.arange(n, dtype=torch.float32), indexing="ij")
    px = 0.0 if direction == "left" else n - 1.0
    py = light_y * (n - 1)
    d = torch.sqrt((xs - px) ** 2 + (ys - py) ** 2)
    return torch.clamp(1 - d / (radius_frac * n), min=0.0)


def run_name(opposite, name=""):
    """The run's folder name; inverted-mask images never mix with the normal ones."""
    return name or "test_sd35_lgtm" + ("_opp" if opposite else "")


def mask_side(direction, opposite):
    """The side the mask goes on: the requested light side, or the other side if opposite."""
    if not opposite:
        return direction
    return "right" if direction == "left" else "left"


def lgtm_noise(z, channels, mask, strength):
    """LGTM's Eq. 4, with a strength knob: z[c] <- z[c] * (1 + strength * mask)."""
    z = z.clone()
    m = mask.to(device=z.device, dtype=z.dtype)
    for c in channels:
        z[:, c] = z[:, c] * (1 + strength * m)
    return z


def stats(img):
    """Mean brightness, mean R/G/B, and left-half minus right-half brightness, all on a 0-255 scale."""
    import numpy as np
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    w = lum.shape[1] // 2
    return dict(brightness=float(lum.mean()), r=float(a[..., 0].mean()), g=float(a[..., 1].mean()),
                b=float(a[..., 2].mean()), left_minus_right=float(lum[:, :w].mean() - lum[:, w:].mean()))


def sheet(rows_of_images, row_labels, col_labels, thumb=160):
    """A labelled grid of thumbnails, to look at by eye."""
    from PIL import Image, ImageDraw
    pad_l, pad_t = 110, 22
    W = pad_l + thumb * len(col_labels)
    H = pad_t + thumb * len(rows_of_images)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    for j, c in enumerate(col_labels):
        draw.text((pad_l + j * thumb + 4, 4), c, fill="black")
    for i, (imgs, lab) in enumerate(zip(rows_of_images, row_labels)):
        draw.text((4, pad_t + i * thumb + thumb // 2 - 6), lab, fill="black")
        for j, im in enumerate(imgs):
            canvas.paste(im.resize((thumb, thumb)), (pad_l + j * thumb, pad_t + i * thumb))
    return canvas


def setup(prompts):
    import sys
    sys.path.insert(0, "/root")
    from sundial.generate import encode_prompts, load_image_model, pick_settings
    s = pick_settings("auto")
    emb = encode_prompts(prompts, s["dtype"], t5_gpu_gb=40)
    cache.commit()
    pipe = load_image_model(s["dtype"])
    return pipe, emb, s


def make(pipe, emb, prompt, latents=None, generator=None, steps=STEPS, guidance=GUIDANCE):
    e = {k: v.to("cuda") for k, v in emb[prompt].items()}
    return pipe(**e, num_inference_steps=steps, guidance_scale=guidance, height=SIZE, width=SIZE,
                latents=latents, generator=generator).images[0]


# ------------------------------------------------------------------ the three steps (GPU)

@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface")], timeout=2 * 3600)
def run_probe(rows: list):
    """Scale each of the 16 channels of the starting noise by each alpha; grid + numbers per prompt."""
    import numpy as np
    import torch
    out = Path(VOL) / "lgtm" / "probe"
    out.mkdir(parents=True, exist_ok=True)
    pipe, emb, s = setup([r["prompt"] for r in rows])
    dtype = pipe.transformer.dtype

    # sanity: our hand-drawn noise gives the same image as the normal pipeline call
    p0 = rows[0]["prompt"]
    a = np.asarray(make(pipe, emb, p0, generator=torch.Generator("cpu").manual_seed(SEED)), dtype=np.float32)
    b = np.asarray(make(pipe, emb, p0, latents=start_noise(SEED, dtype)), dtype=np.float32)
    check = float(np.abs(a - b).max())
    print(f"sanity check: max pixel difference, pipeline noise vs our noise = {check:.1f} (0 = identical)", flush=True)

    table = []
    for r in rows:
        z = start_noise(SEED, dtype)
        base = make(pipe, emb, r["prompt"], latents=z)
        b0 = stats(base)
        grid = []
        for c in range(16):
            row_imgs = []
            for alpha in PROBE_ALPHAS:
                zc = z.clone()
                zc[:, c] = zc[:, c] * alpha
                im = make(pipe, emb, r["prompt"], latents=zc)
                st = stats(im)
                table.append(dict(prompt_id=r["id"], channel=c, alpha=alpha,
                                  d_brightness=round(st["brightness"] - b0["brightness"], 2),
                                  d_r=round(st["r"] - b0["r"], 2), d_g=round(st["g"] - b0["g"], 2),
                                  d_b=round(st["b"] - b0["b"], 2),
                                  d_left_minus_right=round(st["left_minus_right"] - b0["left_minus_right"], 2)))
                row_imgs.append(im)
            grid.append([row_imgs[0], base, row_imgs[1]])
            print(f"  {r['id']} channel {c} done", flush=True)
        sheet(grid, [f"channel {c}" for c in range(16)],
              [f"x{PROBE_ALPHAS[0]}", "base", f"x{PROBE_ALPHAS[1]}"]).save(out / f"grid_{r['id']}.png")
        vol.commit()

    # average over prompts, per channel and alpha, biggest brightness change first
    summ = {}
    for t in table:
        summ.setdefault((t["channel"], t["alpha"]), []).append(t)
    lines = ["channel  alpha  d_brightness  d_R    d_G    d_B    d_left-right   (averaged over prompts)"]
    ranked = sorted(summ.items(), key=lambda kv: -abs(sum(x["d_brightness"] for x in kv[1]) / len(kv[1])))
    for (c, alpha), ts in ranked:
        avg = lambda k: sum(x[k] for x in ts) / len(ts)
        lines.append(f"{c:>7}  {alpha:>5}  {avg('d_brightness'):>12.1f}  {avg('d_r'):>5.1f}  {avg('d_g'):>5.1f}  "
                     f"{avg('d_b'):>5.1f}  {avg('d_left_minus_right'):>12.1f}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(f"sanity max pixel diff: {check:.1f}\n\n" + text + "\n")
    (out / "probe.json").write_text(json.dumps(dict(sanity_max_pixel_diff=check, rows=table), indent=1))
    vol.commit()
    print(text, flush=True)


@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface")], timeout=2 * 3600)
def run_tune(rows: list, channels: list, strengths: list, radius: float, light_y: float, opposite: bool = False):
    """LGTM on 8 training prompts at several strengths; grid + left-right brightness numbers."""
    out = Path(VOL) / "lgtm" / "tune"
    out.mkdir(parents=True, exist_ok=True)
    pipe, emb, s = setup([r["prompt"] for r in rows])
    dtype = pipe.transformer.dtype
    tag = f"ch{'-'.join(map(str, channels))}_r{radius}_y{light_y}" + ("_opp" if opposite else "")
    grid, table = [], []
    for r in rows:
        z = start_noise(SEED, dtype)
        mask = light_mask(mask_side(r["direction"], opposite), radius, light_y)
        imgs = [make(pipe, emb, r["prompt"], latents=z)]
        for st in strengths:
            imgs.append(make(pipe, emb, r["prompt"], latents=lgtm_noise(z, channels, mask, st)))
        sign = 1.0 if r["direction"] == "left" else -1.0     # + = brighter on the requested side
        base_lr = stats(imgs[0])["left_minus_right"]
        for st, im in zip(strengths, imgs[1:]):
            x = stats(im)
            table.append(dict(prompt_id=r["id"], direction=r["direction"], strength=st,
                              brightness=round(x["brightness"], 1),
                              toward_light=round(sign * (x["left_minus_right"] - base_lr), 2)))
        grid.append(imgs)
        print(f"  {r['id']} ({r['direction']}) done", flush=True)
    sheet(grid, [f"{r['direction']}: {r['objects'][0]}" for r in rows],
          ["base"] + [f"s={x}" for x in strengths]).save(out / f"grid_{tag}.png")
    lines = [f"{tag}: strength  mean extra brightness on the requested side (+ = LGTM pushed light the right way)"]
    for st in strengths:
        ts = [t for t in table if t["strength"] == st]
        lines.append(f"  s={st}: {sum(t['toward_light'] for t in ts) / len(ts):+.1f}")
    text = "\n".join(lines)
    (out / f"summary_{tag}.txt").write_text(text + "\n")
    (out / f"tune_{tag}.json").write_text(json.dumps(table, indent=1))
    vol.commit()
    print(text, flush=True)


@app.function(image=image, gpu="L40S", volumes={VOL: vol, CACHE: cache},
              secrets=[modal.Secret.from_name("huggingface")], timeout=8 * 3600)
def run_final(rows: list, channels: list, strength: float, radius: float, light_y: float, opposite: bool = False, run: str = "",
              seed: int = SEED, steps: int = STEPS, guidance: float = GUIDANCE, prompts: str = TEST_FILE,
              direction_text: bool = False):
    """LGTM images, one per prompt. Files: <prompt_id>_s<seed>.png."""
    settings = dict(channels=channels, strength=strength, radius=radius, light_y=light_y, opposite=opposite,
                    seed=seed, size=SIZE, steps=steps, guidance=guidance, model="SD3.5-Medium (untuned)", method="lgtm",
                    prompts_file=prompts, direction_text_removed=not direction_text)
    d = Path(VOL) / "runs" / run_name(opposite, run)
    (d / "images").mkdir(parents=True, exist_ok=True)
    old = d / "settings.json"
    if old.exists() and json.loads(old.read_text()) != settings:
        raise RuntimeError(f"{d.name} was made with other settings: {old.read_text()}. Use a new --name.")
    pipe, emb, s = setup([r["prompt"] for r in rows])
    dtype = pipe.transformer.dtype
    (d / "settings.json").write_text(json.dumps(settings, indent=1))
    for k, r in enumerate(rows):
        z = start_noise(seed, dtype)
        name = f"{r['id']}_s{seed}"
        if not (d / "images" / f"{name}.png").exists():
            lat = z if r["direction"] is None else lgtm_noise(z, channels, light_mask(mask_side(r["direction"], opposite), radius, light_y), strength)
            make(pipe, emb, r["prompt"], latents=lat, steps=steps, guidance=guidance).save(d / "images" / f"{name}.png")
            with (d / "manifest.jsonl").open("a") as f:
                f.write(json.dumps(dict(r, image_id=name, method="lgtm", seed=seed,
                                        base_prompt_id=r["id"], seed_index=0)) + "\n")
        if (k + 1) % 8 == 0 or k + 1 == len(rows):
            vol.commit()
            print(f"  {k + 1}/{len(rows)} prompts done", flush=True)


@app.local_entrypoint()
def main(step: str = "final", channels: str = "7", strengths: str = "0.5,1,2", strength: float = 1.0,
         radius: float = 0.25, light_y: float = 0.5, opposite: bool = False, direction_text: bool = False, name: str = "",
         prompts: str = TEST_FILE, limit: int = 0, seed: int = SEED, steps: int = STEPS, guidance: float = GUIDANCE):
    chans = [int(c) for c in channels.split(",")]
    if step == "probe":
        rows = probe_prompts(load_jsonl(ROOT / "data/prompts/prompts.jsonl"))
        print("probe prompts:", [r["prompt"] for r in rows])
        run_probe.remote(rows)
    elif step == "tune":
        rows = tune_prompts(load_jsonl(ROOT / "data/prompts/prompts.jsonl"))
        print(f"tune: {len(rows)} training prompts, channels {chans}, strengths {strengths}, radius {radius}")
        run_tune.remote(rows, chans, [float(x) for x in strengths.split(",")], radius, light_y, opposite)
    elif step == "final":
        rows = load_jsonl(ROOT / prompts)[:limit or None]
        if not direction_text:
            import sys
            sys.path.insert(0, str(ROOT))
            from sundial.baselines.lgtm import strip_direction_clause
            rows = [dict(r, prompt_original=r["prompt"], prompt=strip_direction_clause(r["prompt"])) for r in rows]
        print(f"final: {len(rows)} prompts x seed {seed}; channels {chans}, strength {strength}")
        run_final.remote(rows, chans, strength, radius, light_y, opposite, name, seed, steps, guidance, prompts, direction_text)
    else:
        raise SystemExit("step must be probe, tune or final")
    src = f"runs/{run_name(opposite, name)}" if step == "final" else "lgtm"
    print(f"done. Download with: modal volume get sundial-baselines {src} runs/")