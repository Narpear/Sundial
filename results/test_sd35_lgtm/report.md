# Direction reward on run `test_sd35_lgtm`

SSIS confidence >= 0.5. Reward = `sundial/reward/direction.py` (no shadow = -1.0). A side counts when |R_dir| > 0.1. 960 images (768 ask for a side). Accuracy and reward are over the prompts that ask for a side.

## 1. Each method

| Method | Mean reward (95% CI) | Correct side | No clear side | Wrong side | No shadow | Correct when a side is read | R_dir when a shadow is found | Mirror flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_sd35_lgtm | -0.44 (-0.48, -0.40) | 20% (17-23%) | 17% | 19% | 44% | 51% (152/300) | -0.00 (n=430) | 86% |

Prompts that ask for no side (reward 0 if a shadow is found, -1 if not): shadow found in test_sd35_lgtm 50% (of 192).

## Side accuracy by phrasing

| phrasing | n | test_sd35_lgtm |
| --- | --- | --- |
| light | 384 | 17% (reward -0.50) |
| shadow | 384 | 22% (reward -0.38) |

## Side accuracy by direction

| direction | n | test_sd35_lgtm |
| --- | --- | --- |
| left | 384 | 24% (reward -0.43) |
| right | 384 | 16% (reward -0.45) |

## Side accuracy by block

| block | n | test_sd35_lgtm |
| --- | --- | --- |
| all_new | 96 | 18% (reward -0.51) |
| id_pairs | 96 | 17% (reward -0.45) |
| id_single | 96 | 21% (reward -0.40) |
| new_object | 96 | 23% (reward -0.41) |
| new_scene | 96 | 21% (reward -0.46) |
| new_source | 96 | 18% (reward -0.47) |
| new_wording | 96 | 20% (reward -0.42) |
| ood_pairs | 96 | 22% (reward -0.42) |

## Side accuracy by setting

| setting | n | test_sd35_lgtm |
| --- | --- | --- |
| indoor | 341 | 18% (reward -0.48) |
| outdoor | 427 | 21% (reward -0.41) |
