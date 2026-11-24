# Final labels for `val_sd35`

## Summary

- **Labelled by**: adithya, aryaman, prerana (240 images each, plus hidden repeats).
- **Do we agree?** Kappa = 0.60 (moderate). All 3 of us gave the same left/right/other answer on 63% of images.
- **Final labels**: 124 everyone agreed; 93 2 of 3 agreed; 14 2 of 3 saw no clear side; 9 still need a team decision.
- **Images from SD3.5-Medium (untuned) follow the requested light direction in 37% of cases** (68 of 183; the true rate is likely between 30% and 44%).
- **All checks**: FAIL (see section 2)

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
| Every image has a final label | 9 | PASS at 0 left | **FAIL** | Run `make adjudicate`, then `make finalize` again. |

## 3. Each person

| Person | Labelled | Matches the other two | Repeats labelled the same | Typical seconds per image | Labels given (left / right / none / unclear / conflict) |
| --- | --- | --- | --- | --- | --- |
| adithya | 250 | 90% | 8 of 10 | 2.9 | 78 / 47 / 57 / 54 / 4 |
| aryaman | 250 | 79% | 8 of 10 | 1.3 | 90 / 63 / 62 / 19 / 6 |
| prerana | 250 | 86% | 9 of 10 | 2.1 | 88 / 48 / 76 / 23 / 5 |

## 4. Final labels

| Final label | Images |
| --- | --- |
| (none yet) | 9 |
| conflict | 1 |
| left | 85 |
| none | 61 |
| other | 14 |
| right | 44 |
| unclear | 26 |

**9 images had no majority.** Review them together with `make adjudicate`, then run `make finalize` again.

## 5. What this says about the images (SD3.5-Medium (untuned))

Images whose prompt asked for a direction: the light came from the requested side in **37%** (68 of 183). Final labels on these images: 80 left, 35 right, 68 other.

By split:

| Split | What it is | Images | Follows the prompt | Likely between |
| --- | --- | --- | --- | --- |
| `val/all_new` | unseen object, scene, light source and wording | 23 | 13% | 5% - 32% |
| `val/id_pairs` | seen words, held-out object-scene pairs; two objects | 22 | 36% | 20% - 57% |
| `val/id_single` | seen words, held-out object-scene pair; one object | 23 | 61% | 41% - 78% |
| `val/new_object` | unseen object; everything else seen | 21 | 43% | 24% - 63% |
| `val/new_scene` | unseen scene; everything else seen | 23 | 43% | 26% - 63% |
| `val/new_source` | unseen light source; everything else seen | 23 | 48% | 29% - 67% |
| `val/new_wording` | unseen wording; everything else seen | 24 | 29% | 15% - 49% |
| `val/ood_pairs` | two unseen objects; everything else seen | 24 | 25% | 12% - 45% |

By kind of sentence:

| The prompt names where... | Images | Follows the prompt | Likely between |
| --- | --- | --- | --- |
| the light is | 92 | 51% | 41% - 61% |
| the shadow falls | 91 | 23% | 16% - 33% |

- Sunny prompts that asked for **no** direction: 29% of 48 images still have a clear light side.
- Overcast prompts: - of 0 images have no clear light side, as expected. If this is low, either SD3.5 ignores "overcast" or we read sides into soft shadows.

Small groups (16 images) have wide ranges: treat per-split differences as hints, not results.
