"""VLM-judge reward (the RQ2 baseline): Qwen2.5-VL-7B-Instruct reads the light direction.

Same method as the validation check in the 27 Nov experiments report (92% on the 92 unanimous val images),
in full precision. Four questions per image, each answered with one word (left / right / none):

    1. LIGHT  question on the image                 "Which side is the main light coming from?"
    2. SHADOW question on the image                 "Which side do they (the cast shadows) fall on?"
    3. LIGHT  question on the left-right mirrored image
    4. SHADOW question on the mirrored image

We read the model's next-token probabilities instead of letting it write: P(left), P(right), P(none),
renormalized over those three words. Every answer is converted to "which side is the LIGHT, in the original
image": a shadow on the right means light from the left (swap), and the mirror swaps once more. The four
triples are averaged. Averaging is where the accuracy comes from: each question alone gets 75-78% and the two
disagree on about half the images; the mirror cancels the model's favourite side.

    light_score = P(right) - P(left)                     in [-1, 1], + = light from the right
    r_vlm       = light_score if the prompt asks for right, -light_score if left, None if no side asked

The model almost never answers "none", so it cannot act as the no-shadow gate (the training reward has none).

The helpers at the top are standard library only (tests/test_vlm.py); VLMJudge needs torch, transformers
>= 4.57 and a GPU. Used by sundial/reward/vlm_server.py (training) and sundial/reward/modal_vlm.py (validation).
"""
from __future__ import annotations

MODELS = {"qwen2.5": "Qwen/Qwen2.5-VL-7B-Instruct",   # named in the midway report; best on our val labels
          "qwen3": "Qwen/Qwen3-VL-8B-Instruct"}      # newer; tested 28 Nov, agreed with people less
ANSWERS = ("left", "right", "none")
QUESTIONS = {
    "light": ("Look at the cast shadows in this image. Which side is the main light coming from? Answer with one "
              "word: left, right, or none (if there is no visible cast shadow)."),
    "shadow": ("Look at the cast shadows in this image. Which side do they fall on, relative to the objects casting "
               "them? Answer with one word: left, right, or none (if there is no visible cast shadow)."),
}
# the four passes: (question, mirrored?)
PASSES = (("light", False), ("shadow", False), ("light", True), ("shadow", True))


# ------------------------------------------------------------------ standard library helpers

def normalize(p_left: float, p_right: float, p_none: float) -> tuple[float, float, float]:
    """Renormalize over the three answers (uniform if the model put no weight on any)."""
    t = p_left + p_right + p_none
    return (1 / 3, 1 / 3, 1 / 3) if t <= 0 else (p_left / t, p_right / t, p_none / t)


def to_light_frame(triple: tuple[float, float, float], question: str, mirrored: bool) -> tuple[float, float, float]:
    """(P left, P right, P none) of one answer -> the same for 'light side in the original image'.
    The shadow question swaps left/right (shadow right = light left); the mirror swaps again."""
    left, right, none = triple
    if (question == "shadow") != mirrored:   # exactly one swap
        left, right = right, left
    return left, right, none


def combine(triples: list[tuple[float, float, float]]) -> dict:
    """Average the four light-frame triples -> light_score, the VLM's side, and whether it saw a shadow."""
    n = len(triples)
    pl = sum(t[0] for t in triples) / n
    pr = sum(t[1] for t in triples) / n
    pn = sum(t[2] for t in triples) / n
    score = pr - pl
    return {"p_left": pl, "p_right": pr, "p_none": pn, "light_score": score,
            "vlm_side": "right" if score > 0 else "left" if score < 0 else "tie",
            "shadow_found": max(pl, pr) > pn}


def r_vlm(light_score: float, direction: str | None) -> float | None:
    """The direction term: + when the light is on the requested side. None when the prompt asks for no side."""
    if direction is None:
        return None
    if direction not in ("left", "right"):
        raise ValueError(f"direction must be left, right or None, got {direction!r}")
    return light_score if direction == "right" else -light_score


# ------------------------------------------------------------------ the model (needs torch + GPU)

class VLMJudge:
    """Loads the VLM once; `score(images)` -> one combine() dict per image (4 questions each).

    Images are resized to size x size (512 = our generation size). Prompts are padded on the LEFT, so the last
    position of every row is where the one-word answer starts."""

    def __init__(self, model: str = "qwen2.5", size: int = 512, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.device, self.size = torch, device, size
        self.model_id = MODELS.get(model, model)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16).to(device).eval()
        tok = self.processor.tokenizer
        # first token of each spelling ("left", "Left", ...); summed per answer
        self.ids = {a: sorted({tok.encode(w, add_special_tokens=False)[0] for w in (a, a.capitalize())})
                    for a in ANSWERS}
        self.chat = {q: self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
            tokenize=False, add_generation_prompt=True) for q, text in QUESTIONS.items()}

    def _triples(self, images: list, questions: list[str]) -> list[tuple[float, float, float]]:
        """One forward pass: (P left, P right, P none) for each (image, question)."""
        torch = self.torch
        inputs = self.processor(text=[self.chat[q] for q in questions], images=images, padding=True,
                                return_tensors="pt").to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(**inputs).logits[:, -1, :].float(), dim=-1)
        cols = [probs[:, self.ids[a]].sum(-1).tolist() for a in ANSWERS]
        return [normalize(*t) for t in zip(*cols)]

    def score(self, images: list, batch_size: int = 8) -> list[dict]:
        from PIL import ImageOps
        out = []
        for i in range(0, len(images), batch_size):
            chunk = [im.convert("RGB").resize((self.size, self.size)) for im in images[i:i + batch_size]]
            mirrored = [ImageOps.mirror(im) for im in chunk]
            ims, qs, meta = [], [], []
            for q, mir in PASSES:
                ims += mirrored if mir else chunk
                qs += [q] * len(chunk)
                meta += [(q, mir)] * len(chunk)
            triples = self._triples(ims, qs)   # 4 * len(chunk) answers, pass by pass
            n = len(chunk)
            for k in range(n):
                light = [to_light_frame(triples[p * n + k], *meta[p * n + k]) for p in range(len(PASSES))]
                out.append(combine(light))
        return out
