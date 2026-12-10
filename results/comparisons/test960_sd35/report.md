# Direction reward on the 960 test prompts

SSIS confidence >= 0.5. Reward = `sundial/reward/direction.py` (no shadow = -1.0). A side counts when |R_dir| > 0.1. 1920 images (1536 ask for a side) in the reference run; paired on (prompt, seed). Accuracy and reward are over the prompts that ask for a side.

## 1. Each method

| Method | Mean reward (95% CI) | Correct side | No clear side | Wrong side | No shadow | Correct when a side is read | R_dir when a shadow is found | Mirror flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_sd35 | -0.23 (-0.26, -0.20) | 32% (29-34%) | 18% | 25% | 26% | 56% (486/869) | +0.04 (n=1143) | 91% |
| test_sd35_lgtm | -0.44 (-0.48, -0.40) | 20% (17-23%) | 17% | 19% | 44% | 51% (152/300) | -0.00 (n=430) | 86% |

Prompts that ask for no side (reward 0 if a shadow is found, -1 if not): shadow found in test_sd35 56% (of 384), test_sd35_lgtm 50% (of 192).

## 2. Paired comparisons (same prompt and seed)

| Comparison | Mean reward difference (95% CI) | Win / tie / loss | Correct only in 2nd / only in 1st | McNemar p | Outcome changed |
| --- | --- | --- | --- | --- | --- |
| test_sd35_lgtm_vs_test_sd35 | -0.17 (-0.22, -0.11) | 251 / 156 / 361 | 92 / 164 | 8e-06 | 59% |

## Side accuracy by phrasing

| phrasing | n | test_sd35 | test_sd35_lgtm |
| --- | --- | --- | --- |
| light | 768 | 35% (reward -0.24) | 17% (reward -0.50) |
| shadow | 768 | 28% (reward -0.22) | 22% (reward -0.38) |

## Side accuracy by direction

| direction | n | test_sd35 | test_sd35_lgtm |
| --- | --- | --- | --- |
| left | 768 | 39% (reward -0.16) | 24% (reward -0.43) |
| right | 768 | 24% (reward -0.30) | 16% (reward -0.45) |

## Side accuracy by block

| block | n | test_sd35 | test_sd35_lgtm |
| --- | --- | --- | --- |
| all_new | 192 | 23% (reward -0.43) | 18% (reward -0.51) |
| id_pairs | 192 | 38% (reward -0.13) | 17% (reward -0.45) |
| id_single | 192 | 38% (reward -0.16) | 21% (reward -0.40) |
| new_object | 192 | 29% (reward -0.25) | 23% (reward -0.41) |
| new_scene | 192 | 32% (reward -0.24) | 21% (reward -0.46) |
| new_source | 192 | 30% (reward -0.19) | 18% (reward -0.47) |
| new_wording | 192 | 30% (reward -0.24) | 20% (reward -0.42) |
| ood_pairs | 192 | 33% (reward -0.18) | 22% (reward -0.42) |

## Side accuracy by setting

| setting | n | test_sd35 | test_sd35_lgtm |
| --- | --- | --- | --- |
| indoor | 682 | 30% (reward -0.27) | 18% (reward -0.48) |
| outdoor | 854 | 33% (reward -0.20) | 21% (reward -0.41) |
