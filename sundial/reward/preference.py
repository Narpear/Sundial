"""R_pref: is the image still good? PickScore, standardized against the untuned model.

PickScore (Kirstain et al., 2023) is CLIP-H fine-tuned on human choices between generated images:
    raw = logit_scale * cos(image embedding, text embedding)
R_pref puts it on the scale of the other terms using the untuned model's scores (the norm):
    z      = (raw - mean) / sd
    R_pref = clip(z, PREF_CLIP_LOW, PREF_CLIP_HIGH)         defaults -3 and 0.5 (RewardConfig)
The term is there to stop quality from dropping, not to push it up: a much worse image is penalized up to
-3, a better one gains at most +0.5 (beyond that it would chase PickScore's own biases). The earlier version
clipped to [-1, 1] (RewardConfig.legacy()).

WHICH SPREAD (fit_norm)
Flow-GRPO normalizes rewards within each prompt's group of images, so a constant shift (the mean) cancels:
only sd matters, and it sets how strongly R_pref pulls against R_dir. The spread that matters is the one
between images of the SAME prompt, so with several seeds per prompt sd is pooled within prompts. With one
seed per prompt it falls back to the overall sd (which also contains prompt-to-prompt differences, so it
is larger and makes R_pref weaker).

WHICH TEXT (scoring_text)
The image is scored against the object(s) and scene only ("a photo of a bench in a grassy field"), not the
full prompt: R_pref should judge quality and content, and leave the lighting to R_dir and R_cons.

Two parts: the scaling below is standard library only (tested anywhere); PickScorer needs torch and
transformers (the sundial-train environment) and imports them only when it is created.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

MODEL = "yuvalkirstain/PickScore_v1"
PROCESSOR = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
NORM_PATH = Path("data/reward/pickscore_norm.json")  # written by scripts/evaluation/pickscore_norm.py
PREF_CLIP_LOW, PREF_CLIP_HIGH = -3.0, 0.5


# ------------------------------------------------------------------------------------- text
def _article(word: str) -> str:
    return f"an {word}" if word[:1].lower() in "aeiou" else f"a {word}"


def scoring_text(objects: list[str], scene: str | None = None) -> str:
    """The text PickScore compares the image with: the object(s) and the scene, no lighting words."""
    if not objects:
        raise ValueError("need at least one object")
    names = [_article(o) for o in objects]
    what = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"a photo of {what}" + (f" {scene}" if scene else "")


# ------------------------------------------------------------------------------------- scaling
def _sd(xs: list[float]) -> float:
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def fit_norm(scores_by_prompt: dict[str, list[float]], source: dict | None = None) -> dict:
    """mean and sd of the untuned model's raw PickScores; sd pooled within prompts when it can be.

    source: where the images came from (run, model, prompt split, ...), saved with the numbers."""
    allx = [x for xs in scores_by_prompt.values() for x in xs]
    if len(allx) < 2:
        raise ValueError("need at least two scores")
    multi = [xs for xs in scores_by_prompt.values() if len(xs) >= 2]
    if multi:
        ss = sum(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) for xs in multi)
        dof = sum(len(xs) - 1 for xs in multi)
        sd, kind = math.sqrt(ss / dof), "within_prompt"
    else:
        sd, kind = _sd(allx), "overall"
    if sd <= 0:
        raise ValueError("all scores are equal: cannot scale")
    return {"mean": sum(allx) / len(allx), "sd": sd, "kind": kind,
            "n_images": len(allx), "n_prompts": len(scores_by_prompt), "model": MODEL, "source": source or {}}


def save_norm(norm: dict, path: Path = NORM_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(norm, indent=1) + "\n")


def load_norm(path: Path = NORM_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/evaluation/pickscore_norm.py on untuned images first")
    return json.loads(path.read_text())


def pref_z(raw: float, norm: dict) -> float:
    return (raw - norm["mean"]) / norm["sd"]


def r_pref(raw: float, norm: dict, low: float = PREF_CLIP_LOW, high: float = PREF_CLIP_HIGH) -> float:
    """A raw PickScore on the reward's scale: clip(z, low, high)."""
    return max(low, min(high, pref_z(raw, norm)))


# ------------------------------------------------------------------------------------- model
class PickScorer:
    """Raw PickScores for a batch of images. Needs torch + transformers; downloads the model once.

        scorer = PickScorer()
        raw = scorer(images, [scoring_text(m["objects"], m["scene"]) for m in rows])   # PIL images
    """

    def __init__(self, device: str | None = None, model: str = MODEL, processor: str = PROCESSOR):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(processor)
        self.model = AutoModel.from_pretrained(model).eval().to(self.device)

    def __call__(self, images: list, texts: list[str], batch_size: int = 16) -> list[float]:
        if len(images) != len(texts):
            raise ValueError(f"{len(images)} images but {len(texts)} texts")
        torch, out = self.torch, []
        for i in range(0, len(images), batch_size):
            im = self.processor(images=images[i:i + batch_size], return_tensors="pt").to(self.device)
            tx = self.processor(text=texts[i:i + batch_size], padding=True, truncation=True, max_length=77,
                                return_tensors="pt").to(self.device)
            with torch.no_grad():
                ie = self.model.get_image_features(**im)
                te = self.model.get_text_features(**tx)
                ie = ie / ie.norm(dim=-1, keepdim=True)
                te = te / te.norm(dim=-1, keepdim=True)
                out += (self.model.logit_scale.exp() * (ie * te).sum(-1)).float().cpu().tolist()
        return out
