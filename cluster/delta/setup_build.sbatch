#!/bin/bash
# SUNDIAL on NCSA Delta, part 2 of 2: compile SSIS on a GPU node and test the whole chain (~30-45 min).
#   sbatch -A <account> cluster/delta/setup_build.sbatch          (after cluster/delta/setup_login.sh)
# Checks, in order: SSIS compiles; SSIS finds the shadows in its own demo photos; the SSIS server answers;
# the training environment sees the GPU and loads SD3.5-M; the reward runs end to end on one image.
#SBATCH --job-name=sundial-setup
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=sundial-setup-%j.out
set -euo pipefail
source "${SUNDIAL_WORK:?export SUNDIAL_WORK before sbatch}/delta_env.sh"
cd "$SUNDIAL_WORK/src"
nvidia-smi --query-gpu=name,memory.total --format=csv

# ------------------------------------------------------------------ compile (CUDA 11.7 from the ssis env)
export CUDA_HOME="$SSIS_ENV" PATH="$SSIS_ENV/bin:$PATH" FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.6" MAX_JOBS=$(nproc)
# CUDA 11.7's nvcc accepts gcc <= 11. Newer systems (Ubuntu 24.04: gcc 13) need gcc-11 installed
# (`sudo apt-get install gcc-11 g++-11`); torch passes $CC to nvcc as -ccbin. Delta's default gcc is older.
if command -v gcc-11 >/dev/null; then export CC=gcc-11 CXX=g++-11; fi
P="$SSIS_ENV/bin/python"
# ask pip, not `import detectron2`: from this folder, the source checkout's detectron2/ directory imports as an
# (empty) package even when nothing is installed, which would skip the build
"$P" -m pip show detectron2 >/dev/null 2>&1 || "$P" -m pip install --no-build-isolation --no-deps -e detectron2
( cd ISD/PythonAPI && sed -i '/distutils: sources/d' pysobatools/_mask.pyx && rm -f pysobatools/*.so pysobatools/_mask.c \
  && "$P" -m pip install --no-build-isolation --no-deps . )
( cd SSIS && "$P" setup.py build develop --no-deps )
CK_DST="$SSIS_ROOT/tools/output/SSISv2_MS_R_101_bifpn_with_offset_class_maskiouv2_da_bl/model_ssisv2_final.pth"
mkdir -p "$(dirname "$CK_DST")" && ln -sf "$SSIS_CKPT" "$CK_DST"
echo "1fed82fb4f79217ea9c730d55c8759a9fdc0c36429965a67dab09c9b1bf004c6  $SSIS_CKPT" | sha256sum -c -

# ------------------------------------------------------------------ SSIS on its demo photos
"$P" -c "import torch, detectron2, adet; print('ssis env: torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
OUT="$SUNDIAL_WORK/runs/_setup_ssis_demo"
"$P" "$SUNDIAL_REPO/sundial/verifier/ssis_detect.py" --ssis-root "$SSIS_ROOT" --images "$SSIS_ROOT/demo/samples" --out "$OUT" --flip
"$P" -c "
import json; rows=[json.loads(l) for l in open('$OUT/pairs.jsonl')]
n=sum(len(r['pairs']) for r in rows); print(f'SSIS demo: {len(rows)} images (with mirrors), {n} object-shadow pairs')
assert n > 0, 'SSIS found no pairs on its own demo photos: the build is broken'"

# ------------------------------------------------------------------ SSIS server + training env + reward
PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))
"$P" "$SUNDIAL_REPO/sundial/verifier/ssis_server.py" --ssis-root "$SSIS_ROOT" --port "$PORT" &
SPID=$!; trap 'kill $SPID 2>/dev/null || true' EXIT
for i in $(seq 120); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 5; kill -0 $SPID; done
export SUNDIAL_SSIS_URL="http://127.0.0.1:$PORT" PYTHONPATH="$SUNDIAL_REPO"
export SUNDIAL_PICKSCORE_NORM="$SUNDIAL_REPO/data/reward/pickscore_norm.json" SUNDIAL_TRAIN_LOG=/tmp/sundial_setup_rewards.jsonl
cd "$SUNDIAL_REPO"
"$TRAIN_ENV/bin/python" - <<EOF
import glob, torch
from PIL import Image
print("train env: torch", torch.__version__, torch.cuda.get_device_name(0))
from sundial.train.reward_fn import make_reward_fn
fn = make_reward_fn("cuda")
ims = [Image.open(p).convert("RGB") for p in sorted(glob.glob("$SSIS_ROOT/demo/samples/*"))[:2]]
md = [{"objects": ["person"], "scene": None, "direction": "left", "n_objects": 1, "id": f"setup{i}", "block": "setup"} for i in range(len(ims))]
out, _ = fn(ims, ["a photo of a person, lit from the left"] * len(ims), md)
print("reward end to end:", {k: [round(v, 3) for v in vs] for k, vs in out.items()})
from diffusers import StableDiffusion3Pipeline
pipe = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-medium", torch_dtype=torch.bfloat16)
print("SD3.5-M loads OK")
EOF
"$TRAIN_ENV/bin/python" -m pytest -q tests/test_ssis_server.py tests/test_reward_combine.py
echo "SETUP OK"
