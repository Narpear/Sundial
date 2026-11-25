# Reward

[← Main page](../../README.md)

Proposal: `R = gate * (alpha * R_dir + beta * R_cons) + gamma * R_pref`

| Component | Asks | Status | Code |
| --- | --- | --- | --- |
| Gate | did SSIS find a shadow it trusts? If not, reward -1 | built | `direction.py` |
| R_dir | do the shadows fall on the requested side? | built; **does not pass its checks yet** | `direction.py` |
| R_cons | do several shadows agree? | not built | |
| R_pref | is the image still good? | not built | |

Today the reward is the gate and R_dir only: the weights are not used yet.

## Gate and R_dir

```
offset = (shadow centre x - object centre x) / object width    over trusted pairs, weighted by shadow area
R_dir  = clip(sign * offset, -1, 1)                            sign = +1 for light from the left, -1 from the right
```

| Case | Reward |
| --- | --- |
| no trusted pair (object and shadow confidence >= 0.5) | -1 |
| prompt asks for a side | R_dir, in [-1, 1] |
| prompt asks for no side | 0 |

## Test it (`sundial-data`, no GPU, no images)

The inputs, `results/<run>/pairs.jsonl`, are in git.

```bash
python -m pytest -q tests/test_reward_direction.py                 # 1. unit tests of the formula
python scripts/evaluation/reward_vs_labels.py --run val_sd35       # 2. reward vs the human labels (240 images)
python scripts/evaluation/verifier_kappa.py --run val_sd35         #    SSIS vs the human labels
python scripts/evaluation/evaluate_run.py --run val_sd35           # 3. score a run: per image and by group
python scripts/evaluation/evaluate_run.py                          # 4. every run, once you are happy
git diff --stat results/                                           #    what changed
```

| Question | Look at |
| --- | --- |
| Does it agree with people? | `results/val_sd35/direction_reward_report.md`: same side on clear images (pass at 90%), Spearman with the votes (pass at 0.6) |
| Does SSIS's side match the labels? | `results/val_sd35/kappa.md` |
| What did each image get? | `results/<run>/scores.csv` |
| Does it flip on mirrored images? | "Mirror flips" in `results/<run>/report.md` |

Current result on `val_sd35`: 74% and 0.57, so both checks fail, mainly from missed shadows (18 of 92 clear images).

Use `val_sd35` to design the reward. Look at the `test_*` runs only to report.

Score one image by hand, or try another cutoff:

```bash
python - <<'PY'
import json
from sundial.reward.direction import direction_reward
row = next(r for r in map(json.loads, open("results/val_sd35/pairs.jsonl")) if not r["flipped"])
for cutoff in (0.5, 0.3):
    print(row["image_id"], cutoff, direction_reward(row["pairs"], "left", min_score=cutoff))
PY
python scripts/evaluation/reward_vs_labels.py --run val_sd35 --min-score 0.3 --out runs/try_cutoff    # the checks, other cutoff
```

## Adding a component

1. Write `sundial/reward/<name>.py`: a function from `pairs` (and the prompt's fields) to a number, with
   `tests/test_reward_<name>.py`.
2. Add its value in `score_rows` and its column in `write_scores` (`sundial/evaluation/scoring.py`).
3. Add its check against the labels next to `sundial/evaluation/reward_vs_labels.py`.

The evaluation scripts currently call `direction_reward` directly, so steps 2 and 3 are needed for a new component to
show up. R_cons can be built from `pairs.jsonl`; R_pref needs the images.
