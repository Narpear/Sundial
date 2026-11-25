# Direction reward on run `test_sd35`

SSIS confidence >= 0.5. Reward = `sundial/reward/direction.py` (no shadow = -1.0). A side counts when |R_dir| > 0.1. 1920 images (1536 ask for a side). Accuracy and reward are over the prompts that ask for a side.

## 1. Each method

| Method | Mean reward (95% CI) | Correct side | No clear side | Wrong side | No shadow | Correct when a side is read | R_dir when a shadow is found | Mirror flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_sd35 | -0.23 (-0.26, -0.20) | 32% (29-34%) | 18% | 25% | 26% | 56% (486/869) | +0.04 (n=1143) | 91% |

Prompts that ask for no side (reward 0 if a shadow is found, -1 if not): shadow found in test_sd35 56% (of 384).

## Side accuracy by phrasing

| phrasing | n | test_sd35 |
| --- | --- | --- |
| light | 768 | 35% (reward -0.24) |
| shadow | 768 | 28% (reward -0.22) |

## Side accuracy by direction

| direction | n | test_sd35 |
| --- | --- | --- |
| left | 768 | 39% (reward -0.16) |
| right | 768 | 24% (reward -0.30) |

## Side accuracy by block

| block | n | test_sd35 |
| --- | --- | --- |
| all_new | 192 | 23% (reward -0.43) |
| id_pairs | 192 | 38% (reward -0.13) |
| id_single | 192 | 38% (reward -0.16) |
| new_object | 192 | 29% (reward -0.25) |
| new_scene | 192 | 32% (reward -0.24) |
| new_source | 192 | 30% (reward -0.19) |
| new_wording | 192 | 30% (reward -0.24) |
| ood_pairs | 192 | 33% (reward -0.18) |

## Side accuracy by setting

| setting | n | test_sd35 |
| --- | --- | --- |
| indoor | 682 | 30% (reward -0.27) |
| outdoor | 854 | 33% (reward -0.20) |
