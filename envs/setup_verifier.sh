#!/usr/bin/env bash
# Builds Detectron2 and SSIS in the sundial-verifier environment, then checks they import.
# Run inside it:  conda activate sundial-verifier && bash envs/setup_verifier.sh
#
# Needs the CUDA 11.3 compiler (nvcc) to build GPU code. Check with `nvcc --version`; if it is
# missing or not 11.x:  conda install -c "nvidia/label/cuda-11.3.1" cuda-toolkit
# Note: CUDA 11.3 predates RTX 40-series GPUs; on those, run the verifier on an older GPU or CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install 'git+https://github.com/facebookresearch/detectron2.git@v0.6'
if [[ ! -d third_party/SSIS ]]; then
  git clone https://github.com/stevewongv/SSIS.git third_party/SSIS
fi
git -C third_party/SSIS rev-parse HEAD > third_party/SSIS.commit
(cd third_party/SSIS && python setup.py build develop)
python -c "import detectron2, adet; print('detectron2 + SSIS import OK')"
cat <<MSG
Still to do by hand (see third_party/SSIS/README.md):
  1. download model_ssisv2_final.pth into third_party/SSIS/tools/output/SSISv2_MS_R_101_bifpn_with_offset_class_maskiouv2_da_bl/
  2. download a SOBA annotation json (only its category list is read)
MSG
