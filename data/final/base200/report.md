# Final labels for `base200`

## Summary

- **Labelled by**: adithya, aryaman, prerana (200 images each, plus hidden repeats).
- **Do we agree?** Kappa = 0.76 (substantial). All 3 of us gave the same left/right/other answer on 77% of images.
- **Final labels**: 138 everyone agreed; 52 2 of 3 agreed; 9 2 of 3 saw no clear side; 1 decided together.
- **Images from SD3.5-Medium (untuned) follow the requested light direction in 44% of cases** (71 of 160; the true rate is likely between 37% and 52%).
- **All checks**: PASS

## How to read this

- **Left / right / other.** For agreement and accuracy we only ask whether the light comes from the left, the right, or neither clearly (none, unclear or conflict all count as *other*).
- **Kappa** measures agreement after removing the agreement you would get by luck: 1 is perfect, 0 is no better than guessing. Above 0.6 is usually called substantial, above 0.8 almost perfect. We use Fleiss' kappa, the version for three or more people.
- **"Likely between"** is a 95% confidence range: with this many images, the true rate for this kind of prompt probably lies in that range. Fewer images, wider range.
- **Final label** = what at least 2 of 3 said; images with no majority are decided by the team together.

## 1. Do we agree?

| Pair | Same left/right/other answer | Kappa |
| --- | --- | --- |
| adithya & aryaman | 84% | 0.75 |
| adithya & prerana | 86% | 0.79 |
| aryaman & prerana | 84% | 0.75 |

Everyone gave exactly the same label (all five options) on 69% of images. Lower is normal: people often differ on none vs unclear, which does not matter for training.

## 2. Checks

| Check | Result | Rule | Status | If not PASS |
| --- | --- | --- | --- | --- |
| We agree enough (Fleiss' kappa on left/right/other) | 0.76 | PASS at 0.6 or more, FAIL below 0.4 | **PASS** |  |
| adithya matches the other two (where they agree) | 92% | PASS at 85% or more | **PASS** |  |
| adithya gives repeated images the same label | 100% | PASS at 85% or more (only 10 repeats) | **PASS** |  |
| aryaman matches the other two (where they agree) | 89% | PASS at 85% or more | **PASS** |  |
| aryaman gives repeated images the same label | 90% | PASS at 85% or more (only 10 repeats) | **PASS** |  |
| prerana matches the other two (where they agree) | 92% | PASS at 85% or more | **PASS** |  |
| prerana gives repeated images the same label | 100% | PASS at 85% or more (only 10 repeats) | **PASS** |  |
| Every image has a final label | 0 | PASS at 0 left | **PASS** |  |

## 3. Each person

| Person | Labelled | Matches the other two | Repeats labelled the same | Typical seconds per image | Labels given (left / right / none / unclear / conflict) |
| --- | --- | --- | --- | --- | --- |
| adithya | 210 | 92% | 10 of 10 | 3.2 | 71 / 40 / 49 / 26 / 14 |
| aryaman | 210 | 89% | 9 of 10 | 2.0 | 83 / 52 / 40 / 21 / 4 |
| prerana | 210 | 92% | 10 of 10 | 1.9 | 85 / 43 / 37 / 26 / 9 |

## 4. Final labels

| Final label | Images |
| --- | --- |
| conflict | 7 |
| left | 78 |
| none | 42 |
| other | 9 |
| right | 42 |
| unclear | 22 |

## 5. What this says about the images (SD3.5-Medium (untuned))

Images whose prompt asked for a direction: the light came from the requested side in **44%** (71 of 160). Final labels on these images: 72 left, 34 right, 54 other.

By split:

| Split | What it is | Images | Follows the prompt | Likely between |
| --- | --- | --- | --- | --- |
| `train` | What the model trains on. 24 objects x 6 scenes x 8 wordings x 2 directions. | 80 | 46% | 36% - 57% |
| `test_new_objects` | Training scenes and wordings, but 8 objects never seen in training (e.g. cat, dog). | 16 | 50% | 28% - 72% |
| `test_new_scenes` | Training objects and wordings, but 3 scenes never seen in training (snow, wooden deck, desert). | 16 | 69% | 44% - 86% |
| `test_new_wording` | Training objects and scenes, but 2 sentence wordings never seen in training. | 16 | 38% | 18% - 61% |
| `test_indoor` | Indoor objects on a table or floor lit by one lamp: a different kind of light than the sun. | 16 | 25% | 10% - 49% |
| `train_pairs` | Two objects in one image, with a direction: both shadows must agree. | 16 | 31% | 14% - 56% |

By kind of sentence:

| The prompt names where... | Images | Follows the prompt | Likely between |
| --- | --- | --- | --- |
| the light is | 80 | 41% | 31% - 52% |
| the shadow falls | 80 | 48% | 37% - 58% |

- Sunny prompts that asked for **no** direction: 70% of 20 images still have a clear light side.
- Overcast prompts: 100% of 20 images have no clear light side, as expected. If this is low, either SD3.5 ignores "overcast" or we read sides into soft shadows.

Small groups (16 images) have wide ranges: treat per-split differences as hints, not results.
