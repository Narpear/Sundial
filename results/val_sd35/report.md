# Direction reward on run `val_sd35`

SSIS confidence >= 0.5. Reward = `sundial/reward/direction.py` (no shadow = -1.0). A side counts when |R_dir| > 0.1. 240 images (192 ask for a side). Accuracy and reward are over the prompts that ask for a side.

## 1. Each method

| Method | Mean reward (95% CI) | Correct side | No clear side | Wrong side | No shadow | Correct when a side is read | R_dir when a shadow is found | Mirror flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val_sd35 | -0.32 (-0.40, -0.23) | 31% (25-38%) | 15% | 19% | 35% | 61% (59/96) | +0.05 (n=124) | 90% |

Prompts that ask for no side (reward 0 if a shadow is found, -1 if not): shadow found in val_sd35 50% (of 48).

## Side accuracy by phrasing

| phrasing | n | val_sd35 |
| --- | --- | --- |
| light | 96 | 40% (reward -0.27) |
| shadow | 96 | 22% (reward -0.37) |

## Side accuracy by direction

| direction | n | val_sd35 |
| --- | --- | --- |
| left | 96 | 42% (reward -0.25) |
| right | 96 | 20% (reward -0.39) |

## Side accuracy by block

| block | n | val_sd35 |
| --- | --- | --- |
| all_new | 24 | 25% (reward -0.54) |
| id_pairs | 24 | 38% (reward -0.15) |
| id_single | 24 | 33% (reward -0.25) |
| new_object | 24 | 25% (reward -0.41) |
| new_scene | 24 | 25% (reward -0.44) |
| new_source | 24 | 38% (reward -0.12) |
| new_wording | 24 | 29% (reward -0.36) |
| ood_pairs | 24 | 33% (reward -0.28) |

## Side accuracy by setting

| setting | n | val_sd35 |
| --- | --- | --- |
| indoor | 94 | 28% (reward -0.33) |
| outdoor | 98 | 34% (reward -0.31) |
