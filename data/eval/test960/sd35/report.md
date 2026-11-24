# Direction reward on the 960 test prompts (SD3.5-M, base vs LGTM)

SSIS confidence >= 0.5. Reward = `sundial/reward/direction.py` (no shadow = -1.0). A side counts when |R_dir| > 0.1. 960 prompts (768 ask for a side), one seed each; paired on (prompt, seed). Accuracy and reward are over the prompts that ask for a side.

## 1. Each method

| Method | Mean reward (95% CI) | Correct side | No clear side | Wrong side | No shadow | Correct when a side is read | R_dir when a shadow is found | Mirror flips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sd35_base | -0.29 (-0.33, -0.24) | 30% (27-33%) | 16% | 23% | 31% | 57% (231/407) | +0.04 (n=527) | 90% |
| sd35_lgtm | -0.44 (-0.48, -0.40) | 20% (17-23%) | 17% | 19% | 44% | 51% (152/300) | -0.00 (n=430) | 86% |
| adithya-sd3.5-m | -0.23 (-0.26, -0.20) | 32% (29-34%) | 18% | 25% | 26% | 56% (486/869) | +0.04 (n=1143) | 91% |

Prompts that ask for no side (reward 0 if a shadow is found, -1 if not): shadow found in sd35_base 51% (of 192), sd35_lgtm 50% (of 192), adithya-sd3.5-m 56% (of 384).

## 2. Paired comparisons (same prompt and seed)

| Comparison | Mean reward difference (95% CI) | Win / tie / loss | Correct only in 2nd / only in 1st | McNemar p | Outcome changed |
| --- | --- | --- | --- | --- | --- |
| sd35_lgtm_vs_sd35_base | -0.16 (-0.21, -0.10) | 254 / 167 / 347 | 87 / 166 | 7.72e-07 | 59% |
| adithya-sd3.5-m_vs_sd35_base | +0.01 (-0.02, +0.04) | 282 / 225 / 261 | 28 / 35 | 0.45 | 16% |
| adithya-sd3.5-m_vs_sd35_lgtm | +0.17 (+0.11, +0.22) | 361 / 156 / 251 | 164 / 92 | 8e-06 | 59% |

## Side accuracy by phrasing

| phrasing | n | sd35_base | sd35_lgtm | adithya-sd3.5-m |
| --- | --- | --- | --- | --- |
| light | 384 | 34% (reward -0.28) | 17% (reward -0.50) | 35% (reward -0.24) |
| shadow | 384 | 26% (reward -0.29) | 22% (reward -0.38) | 28% (reward -0.22) |

## Side accuracy by direction

| direction | n | sd35_base | sd35_lgtm | adithya-sd3.5-m |
| --- | --- | --- | --- | --- |
| left | 384 | 37% (reward -0.22) | 24% (reward -0.43) | 39% (reward -0.16) |
| right | 384 | 23% (reward -0.36) | 16% (reward -0.45) | 24% (reward -0.30) |

## Side accuracy by block

| block | n | sd35_base | sd35_lgtm | adithya-sd3.5-m |
| --- | --- | --- | --- | --- |
| all_new | 96 | 20% (reward -0.51) | 18% (reward -0.51) | 23% (reward -0.43) |
| id_pairs | 96 | 26% (reward -0.36) | 17% (reward -0.45) | 38% (reward -0.13) |
| id_single | 96 | 43% (reward -0.11) | 21% (reward -0.40) | 38% (reward -0.16) |
| new_object | 96 | 31% (reward -0.26) | 23% (reward -0.41) | 29% (reward -0.25) |
| new_scene | 96 | 30% (reward -0.31) | 21% (reward -0.46) | 32% (reward -0.24) |
| new_source | 96 | 29% (reward -0.23) | 18% (reward -0.47) | 30% (reward -0.19) |
| new_wording | 96 | 29% (reward -0.25) | 20% (reward -0.42) | 30% (reward -0.24) |
| ood_pairs | 96 | 32% (reward -0.26) | 22% (reward -0.42) | 33% (reward -0.18) |

## Side accuracy by setting

| setting | n | sd35_base | sd35_lgtm | adithya-sd3.5-m |
| --- | --- | --- | --- | --- |
| indoor | 341 | 26% (reward -0.37) | 18% (reward -0.48) | 30% (reward -0.27) |
| outdoor | 427 | 33% (reward -0.22) | 21% (reward -0.41) | 33% (reward -0.20) |
