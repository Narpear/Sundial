"""Check that your environment is set up: which packages are installed, and whether a GPU is visible.

    python scripts/check_env.py            # run inside any of the three conda environments

Prints one line per item with OK / MISSING, and what each item is needed for. Never changes anything.
"""
from __future__ import annotations

import importlib
import platform
import sys

# (module to import, what it is needed for, which environment should have it)
PACKAGES = [
    ("pytest", "running the tests", "all"),
    ("torch", "generating images and training", "train, verifier"),
    ("diffusers", "SD3.5-Medium", "train"),
    ("transformers", "SD3.5's text encoders", "train"),
    ("accelerate", "loading the model efficiently", "train"),
    ("peft", "LoRA fine-tuning (training)", "train"),
    ("flow_grpo", "RL training (added by envs/setup_train.sh)", "train"),
    ("detectron2", "the SSIS shadow detector", "verifier"),
    ("adet", "SSIS itself (added by envs/setup_verifier.sh)", "verifier"),
]


def check_module(name: str) -> tuple[bool, str]:
    """(installed?, version or error)."""
    try:
        mod = importlib.import_module(name)
    except ImportError:
        return False, "not installed"
    except Exception as e:  # installed but broken (e.g. a failed build)
        return False, f"broken: {type(e).__name__}"
    return True, str(getattr(mod, "__version__", "installed"))


def gpu_status() -> str:
    ok, _ = check_module("torch")
    if not ok:
        return "torch not installed (fine for the data environment)"
    import torch
    if not torch.cuda.is_available():
        return "NO GPU visible to torch (needed for generating images and training)"
    p = torch.cuda.get_device_properties(0)
    bf16 = "yes" if torch.cuda.is_bf16_supported() else "no (float16 will be used)"
    return f"{p.name}, {p.total_memory / 1e9:.1f} GB, CUDA {torch.version.cuda}, bfloat16: {bf16}"


def hf_status() -> str:
    ok, _ = check_module("huggingface_hub")
    if not ok:
        return "huggingface_hub not installed (only needed to download SD3.5)"
    from huggingface_hub import get_token
    return "logged in" if get_token() else "NOT logged in: run `huggingface-cli login` (needed to download SD3.5)"


def main():
    print(f"Python {platform.python_version()} at {sys.executable}")
    for name, why, env in PACKAGES:
        ok, info = check_module(name)
        print(f"  {'OK     ' if ok else 'MISSING'} {name:13s} {info:12s} needed for {why} [{env} env]")
    print(f"GPU: {gpu_status()}")
    print(f"Hugging Face: {hf_status()}")
    print("MISSING is expected for packages that belong to a different environment (see the brackets).")


if __name__ == "__main__":
    main()
