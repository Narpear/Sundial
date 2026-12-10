"""SUNDIAL poster demo, GPU side: untuned SD3.5-Medium and SUNDIAL (SFT + RL, SSIS reward, step 300), same
prompt and seed, side by side.

Both transformers stay on one GPU, so a comparison is two forward passes with no weight swapping:
  untuned  SD3.5-Medium as released
  sundial  SFT v2 step 600 merged in, then the RL LoRA (run rlsft_v3, step 300) merged on top, exactly the
           model scored as `sftrl_ssis_s300` in sundial_eval (README there: merge SFT first, then the RL LoRA)
Sampler = the evaluation sampler (sundial/train/val_eval.py: Flow-GRPO's pipeline_with_logprob, 40 steps,
guidance 4.5, 512 px, no noise), so a test prompt with seed 1000 or 1001 gives the image that was scored.

Weights: SD3.5-M from the sundial-hf-cache volume; LoRAs on the sundial-train volume:
  /sft_v2_step600/lora                 (already there for training)
  /demo/sftrl_ssis_step300             modal volume put sundial-train runs/sftrl_ssis/step300/<file> /demo/sftrl_ssis_step300/<file>

Deploy (on the account that holds those volumes; its HF secret name in SUNDIAL_HF_SECRET):
  SUNDIAL_HF_SECRET=huggingface-aryaman MODAL_PROFILE=andrew modal deploy sundial/demo/modal_demo.py
Then run the page locally: python -m sundial.demo.server   (see sundial/demo/README.md)

Cost: billed only while a container is up. It shuts down after SCALEDOWN seconds without a request; the
first request after that waits for a cold start (about 1-2 minutes, loading weights).
"""
import os
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
REMOTE = "/root/sundial_repo"
OUT, CACHE = "/out", "/cache"
SFT_LORA = f"{OUT}/sft_v2_step600/lora"
RL_LORA = f"{OUT}/demo/sftrl_ssis_step300"
SCALEDOWN = 600          # seconds idle before the GPU shuts down (poster session: server.py --keep-warm)
GPU = "L40S"             # 48 GB: two transformers (2 x 5 GB) + T5-XXL (9.5 GB) + CLIPs + VAE fit with room

app = modal.App("sundial-demo")
out_vol = modal.Volume.from_name("sundial-train")
cache = modal.Volume.from_name("sundial-hf-cache")

_ignore = ["**/__pycache__/**", "**/.git/**", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    # same pins as training/evaluation (sundial/train/modal_train.py), so the sampler is the same code
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.40.0", "accelerate==1.4.0", "diffusers==0.33.1", "peft==0.10.0",
                 "numpy==1.26.4", "pillow==10.4.0", "tqdm==4.67.1", "wandb==0.18.7", "huggingface-hub==0.29.1",
                 "tokenizers==0.19.1", "sentencepiece", "protobuf", "absl-py", "ml_collections", "scipy==1.15.2")
    .env({"HF_HOME": f"{CACHE}/hf", "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1",
          "PYTHONPATH": f"{REMOTE}:{REMOTE}/third_party/flow_grpo"})
    .add_local_dir(ROOT / "third_party/flow_grpo", f"{REMOTE}/third_party/flow_grpo", ignore=_ignore)
    .add_local_dir(ROOT / "sundial", f"{REMOTE}/sundial", ignore=_ignore)
)


@app.cls(image=image, gpu=GPU, volumes={OUT: out_vol, CACHE: cache}, scaledown_window=SCALEDOWN, timeout=600,
         secrets=[modal.Secret.from_name(os.environ.get("SUNDIAL_HF_SECRET", "huggingface"))])
@modal.concurrent(max_inputs=1)
class Demo:
    @modal.enter()
    def load(self):
        import time

        import torch
        from diffusers import SD3Transformer2DModel
        from peft import PeftModel

        from sundial.train.val_eval import MODEL, load_pipeline
        t = time.time()
        self.pipe = load_pipeline()                       # untuned transformer + text encoders + VAE
        self.untuned = self.pipe.transformer
        tr = SD3Transformer2DModel.from_pretrained(MODEL, subfolder="transformer", torch_dtype=torch.bfloat16)
        tr = PeftModel.from_pretrained(tr.to("cuda"), SFT_LORA).merge_and_unload()
        tr = PeftModel.from_pretrained(tr, RL_LORA).merge_and_unload()
        self.sundial = tr.eval()
        self.load_seconds = round(time.time() - t, 1)
        print(f"[demo] loaded in {self.load_seconds}s", flush=True)

    @modal.method()
    def ping(self) -> dict:
        return {"ok": True, "load_seconds": self.load_seconds}

    @modal.method()
    def compare(self, prompt: str, seed: int) -> dict:
        """PNG bytes of both models' image for one prompt and seed, and the seconds each took."""
        import io
        import time

        from sundial.train.val_eval import generate
        prompt = prompt.strip()[:400]
        out = {"prompt": prompt, "seed": int(seed)}
        for name, tr in (("untuned", self.untuned), ("sundial", self.sundial)):
            self.pipe.transformer = tr
            t = time.time()
            im = generate(self.pipe, [prompt], [int(seed)], batch=1)[0]
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            out[name] = buf.getvalue()
            out[f"{name}_seconds"] = round(time.time() - t, 2)
        return out
