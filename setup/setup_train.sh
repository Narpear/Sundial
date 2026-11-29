#!/usr/bin/env bash
# Adds Flow-GRPO (the RL training code) to the sundial-train environment.
# Run inside it:  conda activate sundial-train && bash setup/setup_train.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -d third_party/flow_grpo ]]; then
  git clone https://github.com/yifan123/flow_grpo.git third_party/flow_grpo
fi
if [[ -f third_party/flow_grpo.commit ]]; then
  # use the pinned commit (the one our runs used), not whatever is newest upstream
  git -C third_party/flow_grpo checkout -q "$(cat third_party/flow_grpo.commit)"
else
  git -C third_party/flow_grpo rev-parse HEAD > third_party/flow_grpo.commit
fi
# --no-deps keeps our pinned versions; `pip check` then lists anything Flow-GRPO needs that differs.
pip install -e third_party/flow_grpo --no-deps
pip check || echo "Some versions differ from what Flow-GRPO asks for (see above). Compare with its README and update setup/train.yml."
echo "Flow-GRPO installed at commit $(cat third_party/flow_grpo.commit) (commit this .commit file so everyone uses the same one)."
