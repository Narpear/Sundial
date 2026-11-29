#!/bin/bash
# Copy the repo to a training machine (Delta, AWS), or a finished run back. Run on your own computer.
#   DELTA=<user>@login.delta.ncsa.illinois.edu bash cluster/delta/sync.sh up
#   DELTA=... SUNDIAL_WORK_REMOTE=/work/hdd/<allocation>/<user> bash cluster/delta/sync.sh down <run name>
set -euo pipefail
: "${DELTA:?set DELTA=<user>@login.delta.ncsa.illinois.edu}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
case "${1:-}" in
  up)
    # code, prompts and reward data only: no images, results, runs or git history
    rsync -av --delete --exclude .git --exclude runs --exclude results --exclude '__pycache__' \
      --exclude '*.pyc' --exclude '*.docx' --exclude '*.pdf' --exclude '*.zip' --exclude sundial_zips \
      --exclude data/labelsets --exclude 'third_party/flow_grpo/.git' --exclude 'third_party/flow_grpo/dataset' \
      "$REPO/" "$DELTA:sundial/" ;;
  down)
    NAME="${2:?run name}"
    : "${SUNDIAL_WORK_REMOTE:?set SUNDIAL_WORK_REMOTE to SUNDIAL_WORK on Delta}"
    mkdir -p "$REPO/runs/$NAME"
    rsync -av --exclude checkpoints --exclude dataset "$DELTA:$SUNDIAL_WORK_REMOTE/runs/$NAME/" "$REPO/runs/$NAME/" ;;
  *) echo "usage: sync.sh up | down <run name>"; exit 1 ;;
esac
