#!/bin/bash
# SUNDIAL on NCSA Delta, part 1 of 2 (login node, ~30-40 min, needs internet):
#   Python environments, source code of SSIS and its dependencies, model weights.
# Part 2 (cluster/delta/setup_build.sbatch, a short GPU job) compiles SSIS and tests everything.
#
#   export SUNDIAL_WORK=/work/hdd/<your allocation>/$USER     # big disk; NOT your 100 GB home
#   bash cluster/delta/setup_login.sh
#
# Everything goes under $SUNDIAL_WORK: miniforge/, envs/{train,ssis}/, src/, hf/, ssis_ckpt/, runs/.
# Before running: `huggingface-cli login` is done further down by you (the SD3.5-M licence must be accepted on
# your HF account); the token stays on Delta.
set -euo pipefail
: "${SUNDIAL_WORK:?set SUNDIAL_WORK to a folder on /work (see the top of this file)}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$SUNDIAL_WORK"/{envs,src,hf,ssis_ckpt,runs,tmp}
cd "$SUNDIAL_WORK"
# unpack big downloads (torch is several GB) in /work, not the login node's /tmp, which every user shares
export TMPDIR="$SUNDIAL_WORK/tmp"

# --------------------------------------------------------------------------------------- conda
if [ ! -x miniforge/bin/conda ]; then
  curl -fsSL -o "$TMPDIR/miniforge.sh" https://github.com/conda-forge/miniforge/releases/download/24.11.3-0/Miniforge3-24.11.3-0-Linux-x86_64.sh
  bash "$TMPDIR/miniforge.sh" -b -p "$SUNDIAL_WORK/miniforge"
fi
CONDA="$SUNDIAL_WORK/miniforge/bin/conda"
export PIP_CACHE_DIR="$SUNDIAL_WORK/pip_cache"   # keep pip's cache off the 100 GB home

# --------------------------------------------------------------------------------------- training env
# same pins as the Modal image that ran smoke_v5 / check_v1 (sundial/train/modal_train.py)
if [ ! -x envs/train/bin/python ]; then
  "$CONDA" create -y -p envs/train python=3.11
fi
T=envs/train/bin/pip
$T install torch==2.6.0 torchvision==0.21.0 --extra-index-url https://download.pytorch.org/whl/cu124
$T install transformers==4.40.0 accelerate==1.4.0 diffusers==0.33.1 peft==0.10.0 numpy==1.26.4 pillow==10.4.0 \
  tqdm==4.67.1 wandb==0.18.7 huggingface-hub==0.29.1 tokenizers==0.19.1 sentencepiece protobuf absl-py \
  ml_collections scipy==1.15.2 matplotlib pytest

# --------------------------------------------------------------------------------------- SSIS env
# same as sundial/verifier/modal_ssis.py: Python 3.11, torch 2.0.1+cu117, detectron2 @ 247691a, SSIS @ 9a1cac2.
# The CUDA 11.7 compiler comes from conda (Delta's modules are newer); compiled in part 2.
if [ ! -x envs/ssis/bin/python ]; then
  "$CONDA" create -y -p envs/ssis python=3.11
  "$CONDA" install -y -p envs/ssis -c "nvidia/label/cuda-11.7.1" cuda-toolkit
fi
S=envs/ssis/bin/pip
$S install numpy==1.23.5 "Pillow<10" "setuptools<70" wheel ninja
$S install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
$S install numpy==1.23.5 cython opencv-python-headless scikit-image kornia==0.5.6 pycocotools gdown tqdm matplotlib \
  "Pillow<10" "termcolor>=1.1" "yacs>=0.1.6" tabulate cloudpickle tensorboard python-Levenshtein Polygon3 shapely \
  fvcore iopath omegaconf hydra-core
cd src
[ -d detectron2 ] || { git clone https://github.com/facebookresearch/detectron2.git && git -C detectron2 checkout 247691a1c292654867deb35cabb27f18d75a1363; }
[ -d ISD ] || { git clone https://github.com/stevewongv/InstanceShadowDetection ISD && git -C ISD checkout 3e63c18; }
[ -d SSIS ] || { git clone https://github.com/stevewongv/SSIS && git -C SSIS checkout 9a1cac2; }
cd ..

# --------------------------------------------------------------------------------------- SSIS checkpoint
CK=ssis_ckpt/model_ssisv2_final.pth
if [ ! -f "$CK" ]; then
  envs/ssis/bin/python -c "import gdown; fs=gdown.download_folder('https://drive.google.com/drive/folders/1MKxyq3R6AUeyLai9i9XWzG2C_n5f0ppP', skip_download=True); [gdown.download(id=f.id, output='$CK') for f in fs if f.path.endswith('model_ssisv2_final.pth')]" \
    || echo "!! Google Drive download failed: copy the checkpoint here instead (cluster/delta/README.md, step 2)"
fi

# --------------------------------------------------------------------------------------- settings file
cat > delta_env.sh <<EOF
# sourced by the job scripts
export SUNDIAL_WORK="$SUNDIAL_WORK"
export SUNDIAL_REPO="$REPO"
export TRAIN_ENV="$SUNDIAL_WORK/envs/train"
export SSIS_ENV="$SUNDIAL_WORK/envs/ssis"
export SSIS_ROOT="$SUNDIAL_WORK/src/SSIS"
export SSIS_CKPT="$SUNDIAL_WORK/$CK"
export HF_HOME="$SUNDIAL_WORK/hf"
export PIP_CACHE_DIR="$SUNDIAL_WORK/pip_cache"
export TMPDIR="$SUNDIAL_WORK/tmp"
export WANDB_MODE=offline
EOF
echo
echo "Done. Next:"
echo "  1. export HF_HOME=$SUNDIAL_WORK/hf && $SUNDIAL_WORK/envs/train/bin/huggingface-cli login"
echo "  2. bash cluster/delta/download_models.sh"
echo "  3. sbatch -A <account> cluster/delta/setup_build.sbatch"
