#!/bin/bash
# Download the models training uses into $SUNDIAL_WORK/hf (login node; after `huggingface-cli login`).
#   SD3.5-M (gated: needs the licence accepted on your HF account), PickScore, its CLIP processor.
set -euo pipefail
: "${SUNDIAL_WORK:?}"
source "$SUNDIAL_WORK/delta_env.sh"
"$TRAIN_ENV/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download
for repo, kw in (("stabilityai/stable-diffusion-3.5-medium", {}),
                 ("yuvalkirstain/PickScore_v1", {}),
                 ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
                  {"allow_patterns": ["*.json", "*.txt", "tokenizer*", "vocab*", "merges*"]})):
    print("downloading", repo, flush=True)
    snapshot_download(repo, **kw)
print("models ready")
EOF
du -sh "$HF_HOME"
