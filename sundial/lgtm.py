"""LGTM baseline (Morita et al., 2026, arXiv:2603.24086): steer the light by editing the starting noise.

WHAT THE PAPER DOES
Diffusion starts from random noise z_T with a few channels (SDXL: 4). The authors found that, in SDXL,
channel 1 of that noise is tied to brightness and light direction. LGTM makes a light mask m_l that is
1 at the light source and fades linearly to 0 at distance r (Eq. 3):

    m_l(i, j) = max(0, 1 - d(i, j) / r)

and boosts only that channel of the noise inside the mask (Eq. 4):

    z_T[channel] = z_T[channel] * (1 + m_l)

Nothing else changes: same model, same prompt, same sampler. Paper setting: SDXL, 1024x1024, DDIM,
50 steps, guidance 7.5.

WHAT THE PAPER DOES NOT SAY, AND WHAT WE CHOSE (all settable, report them)
- Where "light from the left" is: the paper's interface lets the user click a point or draw a line.
  We use a vertical LINE along the requested edge (shape="line"), so d = horizontal distance from that
  edge. shape="point" puts a point at the middle of that edge instead.
- The radius r: not reported. Default: half the image width (radius=0.5).
- "Channel 1": the paper numbers channels 1-4, so it is the first channel, index 0 here. (In SD/SDXL's
  latent space, the first channel is known to carry brightness, which matches the paper.)
- The prompt: the paper's Fig. 1 and Fig. 2 give LGTM the plain prompt ("Photo of the cat sitting in the
  park") and the light only through the mask; the light phrase ("light coming from the top right") is
  added only for the prompt-engineering SDXL baseline. Our test prompts contain the light phrase, so
  strip_direction_clause() removes it for LGTM runs (run_baseline.py --no-direction-text).
- Strength: Eq. 4 at full strength (up to 2x the noise) turned the boosted side of SDXL images into
  black-and-white blobs in our runs. `strength` s scales the mask: z * (1 + s * m_l). s = 1 is the paper.
- SD3.5: its noise has 16 channels and no channel has been identified. scripts/lgtm_channel_sweep.py
  repeats the paper's channel analysis on SD3.5 to pick one, instead of guessing.

The same seed gives exactly the same starting noise as the untuned run, so an LGTM image differs from
its untuned twin only through the boosted channel.
"""
from __future__ import annotations

import math
import re

SDXL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_VAE_ID = "madebyollin/sdxl-vae-fp16-fix"  # SDXL's own decoder gives black images in float16
SHAPES = ("line", "point")


# ------------------------------------------------------------------ the mask (standard library)

def light_mask(height: int, width: int, direction: str, radius: float = 0.5, shape: str = "line") -> list[list[float]]:
    """Eq. 3 on the latent grid. `radius` is a fraction of the width. Returns height x width values in [0, 1]."""
    if direction not in ("left", "right"):
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")
    if radius <= 0:
        raise ValueError("radius must be positive")
    r = radius * width
    src_x = 0.0 if direction == "left" else width - 1.0
    src_y = (height - 1) / 2
    rows = []
    for i in range(height):
        row = []
        for j in range(width):
            d = abs(j - src_x) if shape == "line" else math.hypot(j - src_x, i - src_y)
            row.append(max(0.0, 1.0 - d / r))
        rows.append(row)
    return rows


# ------------------------------------------------------------------ prompts (standard library)

_SIDE = re.compile(r"\b(left|right)\b")


def strip_direction_clause(prompt: str) -> str:
    """'a photo of a bear on a sandy beach, sunlight coming from the left' -> 'a photo of a bear on a
    sandy beach'. Every direction prompt in data/prompts ends with ', <clause naming left/right>'.
    Prompts without such a clause are returned unchanged."""
    head, sep, tail = prompt.rpartition(", ")
    if sep and _SIDE.search(tail) and not _SIDE.search(head):
        return head
    return prompt


# ------------------------------------------------------------------ noise (needs torch)

def initial_noise(shape: tuple, seed: int, dtype):
    """The starting noise exactly as diffusers makes it for a CPU generator with this seed, so the
    untuned and LGTM runs start from the same noise."""
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    return randn_tensor(shape, generator=torch.Generator("cpu").manual_seed(int(seed)),
                        device=torch.device("cpu"), dtype=dtype)


def apply_lgtm(noise, direction: str | None, channel: int, radius: float = 0.5, shape: str = "line",
               strength: float = 1.0):
    """Eq. 4: boost one channel of the noise inside the light mask, z * (1 + strength * m).
    No direction -> unchanged."""
    import torch
    if direction is None:
        return noise
    _, c, h, w = noise.shape
    if not 0 <= channel < c:
        raise ValueError(f"channel must be in 0..{c - 1}, got {channel}")
    m = torch.tensor(light_mask(h, w, direction, radius, shape), dtype=torch.float32)
    out = noise.clone()
    out[:, channel] = (noise[:, channel].float() * (1 + strength * m)).to(noise.dtype)
    return out


def latents_maker(model: str, size: int, dtype, lgtm: bool, channel: int, radius: float, shape: str,
                  strength: float = 1.0):
    """Returns job -> starting noise for that job's seed (LGTM-edited if `lgtm`)."""
    n_channels = {"sd35": 16, "sdxl": 4}[model]
    grid = (1, n_channels, size // 8, size // 8)

    def make(job):
        z = initial_noise(grid, job["seed"], dtype)
        return apply_lgtm(z, job.get("direction"), channel, radius, shape, strength) if lgtm else z
    return make


# ------------------------------------------------------------------ SDXL (needs torch + diffusers)

def load_sdxl(model_id: str = SDXL_ID):
    """SDXL in float16 for an 8 GB GPU: only the part in use sits on the GPU (model CPU offload), and the
    final image is decoded in tiles. DDIM sampler, as in the paper."""
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionXLPipeline
    vae = AutoencoderKL.from_pretrained(SDXL_VAE_ID, torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.float16,
                                                     variant="fp16", use_safetensors=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)
    return pipe


# ------------------------------------------------------------------ channel analysis (standard library)

def brightness_asymmetry(image) -> float:
    """Mean brightness of the left half minus the right half, 0-255 scale (a PIL image)."""
    from PIL import ImageStat
    g = image.convert("L")
    w, h = g.size
    left = ImageStat.Stat(g.crop((0, 0, w // 2, h))).mean[0]
    right = ImageStat.Stat(g.crop((w - w // 2, 0, w, h))).mean[0]
    return left - right


def saturated_fraction(image, side: str, dark: int = 8, bright: int = 247) -> float:
    """Share of pixels in the `side` half that are almost pure black or white: the blob artifact."""
    g = image.convert("L")
    w, h = g.size
    box = (0, 0, w // 2, h) if side == "left" else (w - w // 2, 0, w, h)
    hist = g.crop(box).histogram()
    return (sum(hist[:dark + 1]) + sum(hist[bright:])) / max(sum(hist), 1)


def channel_scores(asym: dict[tuple[int, str], list[float]]) -> list[dict]:
    """asym[(channel, direction)] = brightness asymmetry per prompt. A channel that carries light makes
    the image brighter on the side LGTM boosts, so its score = mean(asym with left mask) - mean(asym with
    right mask) is large and positive. Returns channels sorted best first."""
    out = []
    for c in sorted({c for c, _ in asym}):
        left, right = asym.get((c, "left"), []), asym.get((c, "right"), [])
        if not left or not right:
            continue
        diffs = [a - b for a, b in zip(left, right)]
        mean = sum(diffs) / len(diffs)
        agree = sum(d > 0 for d in diffs) / len(diffs)
        out.append({"channel": c, "score": mean, "prompts_agreeing": agree, "n": len(diffs)})
    return sorted(out, key=lambda r: -r["score"])