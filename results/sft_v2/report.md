# SFT v2: evaluation as in the 27 Nov experiments report

Validation prompts only (192 with a direction, 48 without); full prompts with the direction words, no LGTM; seed 1000 + i (with a direction) / 2000 + i (without), as `modal_sft.py` val() / val_nodir(); Flow-GRPO evaluation sampler (40 steps, guidance 4.5, 512 px). Clear side = at least 0.3 object widths. Same prompt and seed for every model.

## Main result (192 prompts with a direction)

| | untrained | step_00300 | step_00600 | step_00900 | step_01200 |
|---|---|---|---|---|---|
| Shadow on the correct side | 23% (44) | 31% (59) | 35% (68) | 36% (70) | 32% (62) |
| Shadow on the wrong side | 18% (34) | 19% (36) | 11% (21) | 15% (28) | 9% (17) |
| No clear side | 48% | 43% | 47% | 39% | 50% |
| No shadow | 11% | 8% | 6% | 10% | 9% |
| Correct, among sideways shadows | 56% | 62% | 76% | 71% | 78% |
| Shadow clearly sideways | 41% | 49% | 46% | 51% | 41% |
| Gap (object widths) | +0.06 | +0.15 | +0.32 | +0.29 | +0.32 |
| Shift toward correct side vs untrained [95% CI] | - | +0.043 [-0.031, +0.115] | +0.122 [+0.051, +0.189] | +0.103 [+0.028, +0.176] | +0.118 [+0.048, +0.189] |
| Better than untrained? (p) | - | no (0.2484) | yes (0.0008) | yes (0.0082) | yes (0.0013) |
| Fixed / broke vs untrained (McNemar p) | - | 37 / 22 (0.067) | 44 / 20 (0.004) | 43 / 17 (0.001) | 43 / 25 (0.038) |
| PickScore mean, all 240 | 22.74 | 22.68 | 22.72 | 22.78 | 22.80 |
| PickScore change vs untrained, 192 [95% CI] | - | -0.058 [-0.163, +0.045] | -0.024 [-0.133, +0.082] | +0.047 [-0.055, +0.152] | +0.064 [-0.043, +0.173] |

## By wording (correct % / wrong %)

| wording | untrained | step_00300 | step_00600 | step_00900 | step_01200 |
|---|---|---|---|---|---|
| light (96) | 26 / 10 | 35 / 15 | 39 / 4 | 30 / 11 | 34 / 6 |
| shadow (96) | 20 / 25 | 26 / 23 | 32 / 18 | 43 / 18 | 30 / 11 |

## No direction (48) and two objects

| | untrained | step_00300 | step_00600 | step_00900 | step_01200 |
|---|---|---|---|---|---|
| No direction: shadow found (of 48) | 34 | 37 | 39 | 39 | 36 |
| - sideways, left / right | 6 / 8 | 7 / 7 | 9 / 9 | 8 / 7 | 3 / 3 |
| Two objects: both shadows found | 26 of 48 | 22 of 48 | 29 of 48 | 24 of 48 | 30 of 48 |
| - both pointing the same way | 58% | 77% | 83% | 67% | 60% |

Best checkpoint by correct-side % (tie-break: fewer wrong-side): **step_00900**.

Evaluation GPU time 49 min, about $2.02 (A100-80GB list rate, GPU only; SSIS calls excluded).
