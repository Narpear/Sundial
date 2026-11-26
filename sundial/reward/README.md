# Reward

[← Main page](../../README.md)

`R = alpha * R_dir + beta * R_cons + gamma * R_pref`; with no trusted pair (the gate) `R = -1 + gamma * R_pref`.

| Component | Asks | Status | Code |
| --- | --- | --- | --- |
| Gate | did SSIS find a shadow it trusts? | built | `pairs.py`, applied in `combine.py` |
| R_dir | do the shadows fall on the requested side? | built; **does not pass its checks yet** | `direction.py` |
| R_cons | do several shadows lean the same way? | built; logged in `scores.csv`, not yet in `reward` | `consistency.py` |
| R_pref | has quality dropped? (PickScore) | built; needs its norm (below) | `preference.py` |
| Settings | weights (alpha 1.0, beta 0.5, gamma 0.1: not tuned), R_cons mode, R_pref clip | | `config.py` |
| Total | the gate and the weights | built | `combine.py` |

```python
from sundial.reward.combine import reward
from sundial.reward.config import RewardConfig, check_ordering
cfg = RewardConfig(alpha=0.8)              # RewardConfig.legacy() = the earlier R_cons and R_pref
print(check_ordering(cfg))                 # single-object prompt: correct > soft > wrong > none?
reward(pairs, "left", pickscore=21.3, norm=norm, cfg=cfg)
# {"reward", "terms": {"dir", "cons", "pref"}, "r_dir", "r_cons", "r_pref", "shadow_found", "config"}
```

`RewardConfig` warns when `alpha >= 1`: a single shadow on the wrong side (-alpha) would then score no better than
no shadow (-1). The evaluation scripts still report the gate + R_dir as `reward`; `scores.csv` also has `r_cons`.

## R_cons

`a` = shadow area, `d` = offset in object widths, over trusted pairs; `total = sum a|d|`, `net = |sum a d|`.

| `cons_mode` | R_cons | Notes |
| --- | --- | --- |
| `v2` (default) | fewer than 2 pairs: 0; else `1 - (total - net) / (total + eps)`, `eps = cons_eps_frac * sum a` (0.05) | in [0, 1]; no bonus for one shadow; tiny opposite offsets are not punished like real opposite shadows |
| `legacy` | `net / total` | one pair always 1; tiny opposite offsets give ~0 |

R_cons needs no requested side, so it also scores prompts that ask for none.

## R_pref

```
z = (PickScore - mean) / sd;   R_pref = clip(z, pref_clip_low, pref_clip_high)      defaults -3 and 0.5 (legacy: -1, 1)
```

The image is scored against "a photo of <objects> <scene>" (no lighting words). The term guards quality: a much
worse image costs up to -3, a better one gains at most +0.5. `mean` and `sd` come from untuned images of
**training** prompts, saved with their source in `data/reward/pickscore_norm.json` (not fitted yet). `sd` is pooled
within prompts when there are 2+ seeds, else overall; see `scripts/evaluation/reward_spread.py` for why it matters.

```bash
python scripts/evaluation/pickscore_norm.py --run <untuned training-prompt run>                 # sundial-train env
python scripts/evaluation/reward_spread.py --run test_sd35 --pickscore runs/pickscore/test_sd35.jsonl  # gamma's real pull
```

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
python -m pytest -q tests/test_reward_*.py                         # 1. unit tests of every term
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
show up. R_cons is computed from `pairs.jsonl`; R_pref needs the images.
