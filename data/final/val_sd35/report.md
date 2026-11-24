# Final labels for `val_sd35`

## Summary

- **Labelled by**: adithya, aryaman, prerana (240 images each, plus hidden repeats).
- **Do we agree?** Kappa = 0.60 (moderate). All 3 of us gave the same left/right/other answer on 63% of images.
- **Final labels**: 124 everyone agreed; 93 2 of 3 agreed; 14 2 of 3 saw no clear side; 9 decided together.
- **Images from SD3.5-Medium (untuned) follow the requested light direction in 36% of cases** (70 of 192; the true rate is likely between 30% and 43%).
- **All checks**: WARN (see section 2)

## How to read this

- **Left / right / other.** For agreement and accuracy we only ask whether the light comes from the left, the right, or neither clearly (none, unclear or conflict all count as *other*).
- **Kappa** measures agreement after removing the agreement you would get by luck: 1 is perfect, 0 is no better than guessing. Above 0.6 is usually called substantial, above 0.8 almost perfect. We use Fleiss' kappa, the version for three or more people.
- **"Likely between"** is a 95% confidence range: with this many images, the true rate for this kind of prompt probably lies in that range. Fewer images, wider range.
- **Final label** = what at least 2 of 3 said; images with no majority are decided by the team together.

## 1. Do we agree?

| Pair | Same left/right/other answer | Kappa |
| --- | --- | --- |
| adithya & aryaman | 73% | 0.59 |
| adithya & prerana | 79% | 0.67 |
| aryaman & prerana | 70% | 0.54 |

Everyone gave exactly the same label (all five options) on 52% of images. Lower is normal: people often differ on none vs unclear, which does not matter for training.

## 2. Checks

| Check | Result | Rule | Status | If not PASS |
| --- | --- | --- | --- | --- |
| We agree enough (Fleiss' kappa on left/right/other) | 0.6 | PASS at 0.6 or more, FAIL below 0.4 | **WARN** | Do another practice round, agree on the hard cases, and relabel. |
| adithya matches the other two (where they agree) | 90% | PASS at 85% or more | **PASS** |  |
| adithya gives repeated images the same label | 80% | PASS at 85% or more (only 10 repeats) | **WARN** | Labels drift for the same image: slow down and re-read the rules. |
| aryaman matches the other two (where they agree) | 79% | PASS at 85% or more | **WARN** | Compare a few images together. Near 0% on left/right images means left and right are swapped (labelling the shadow side). |
| aryaman gives repeated images the same label | 80% | PASS at 85% or more (only 10 repeats) | **WARN** | Labels drift for the same image: slow down and re-read the rules. |
| prerana matches the other two (where they agree) | 86% | PASS at 85% or more | **PASS** |  |
| prerana gives repeated images the same label | 90% | PASS at 85% or more (only 10 repeats) | **PASS** |  |
| Every image has a final label | 0 | PASS at 0 left | **PASS** |  |

## 3. Each person

| Person | Labelled | Matches the other two | Repeats labelled the same | Typical seconds per image | Labels given (left / right / none / unclear / conflict) |
| --- | --- | --- | --- | --- | --- |
| adithya | 250 | 90% | 8 of 10 | 2.9 | 78 / 47 / 57 / 54 / 4 |
| aryaman | 250 | 79% | 8 of 10 | 1.3 | 90 / 63 / 62 / 19 / 6 |
| prerana | 250 | 86% | 9 of 10 | 2.1 | 88 / 48 / 76 / 23 / 5 |

## 4. Final labels

| Final label | Images |
| --- | --- |
| conflict | 4 |
| left | 88 |
| none | 62 |
| other | 14 |
| right | 44 |
| unclear | 28 |

## 5. What this says about the images (SD3.5-Medium (untuned))

Images whose prompt asked for a direction: the light came from the requested side in **36%** (70 of 192). Final labels on these images: 83 left, 35 right, 74 other.

By split:

| Split | What it is | Images | Follows the prompt | Likely between |
| --- | --- | --- | --- | --- |
| `val/all_new` | unseen object, scene, light source and wording | 24 | 12% | 4% - 31% |
| `val/id_pairs` | seen words, held-out object-scene pairs; two objects | 24 | 33% | 18% - 53% |
| `val/id_single` | seen words, held-out object-scene pair; one object | 24 | 58% | 39% - 76% |
| `val/new_object` | unseen object; everything else seen | 24 | 42% | 24% - 61% |
| `val/new_scene` | unseen scene; everything else seen | 24 | 42% | 24% - 61% |
| `val/new_source` | unseen light source; everything else seen | 24 | 50% | 31% - 69% |
| `val/new_wording` | unseen wording; everything else seen | 24 | 29% | 15% - 49% |
| `val/ood_pairs` | two unseen objects; everything else seen | 24 | 25% | 12% - 45% |

By kind of sentence:

| The prompt names where... | Images | Follows the prompt | Likely between |
| --- | --- | --- | --- |
| the light is | 96 | 50% | 40% - 60% |
| the shadow falls | 96 | 23% | 16% - 32% |

- Sunny prompts that asked for **no** direction: 29% of 48 images still have a clear light side.
- Overcast prompts: - of 0 images have no clear light side, as expected. If this is low, either SD3.5 ignores "overcast" or we read sides into soft shadows.

Small groups (16 images) have wide ranges: treat per-split differences as hints, not results.
