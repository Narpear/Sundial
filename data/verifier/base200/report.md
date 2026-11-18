# SSIS verifier vs human labels (`base200`)

## Summary

- **Decision: DOES NOT PASS.** Bar: kappa >= 0.6 and left/right calls >= 85% correct, on the held-out half.
- **Kappa 0.56** (bootstrap 95%: 0.41 to 0.70) -> FAIL. For comparison, two of us agree at kappa 0.75-0.79.
- **Left/right calls correct: 78%** (43 of 55; likely 66-87%) -> FAIL. A call on an image we labelled other counts as wrong; among images both call left or right it is 100% (43).
- **Says other on 45%** of held-out images (we said other on 41%); it gives a side on 73% of the images we gave a side.
- Tuned on 100 images, tested on 100 others (2016 threshold settings tried).

## 1. Held-out half

| | Tuned thresholds | Smoke-test defaults (untuned) |
| --- | --- | --- |
| Kappa | **0.56** | 0.54 |
| Left/right calls correct (strict) | **78%** (43/55) | 69% (49/71) |
| ... among images both call left/right | 100% (43) | 96% (51) |
| Says other | 45% | 29% |
| Gives a side when we did | 73% | 86% |

Tune half with the chosen thresholds: kappa 0.75, left/right 89%. The 10 best settings on the tune half give, on the test half, kappa 0.55-0.60 and left/right 76%-78%: how much the result depends on the exact choice.

Held-out confusion (rows: our final label, columns: verifier):

| human \ verifier | left | right | other |
| --- | --- | --- | --- |
| left | 27 | 0 | 10 |
| right | 0 | 16 | 6 |
| other | 9 | 3 | 29 |

**Chosen thresholds:** `conf_th=0.5`, `min_shadow_area=0.0005`, `min_len=0.04`, `min_horiz=0.4`, `min_agree=0.0`, `contact=centre`, `min_rel_offset=0.0`

**Other random halves** (same tuning, different split seed; the decision uses seed 0 only):

| Split seed | Tune kappa | Test kappa | Left/right correct (strict) | ... both left/right | Says other |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.67 | 0.56 | 71% (66 calls) | 96% | 34% |
| 2 | 0.69 | 0.63 | 79% (58 calls) | 98% | 42% |
| 3 | 0.81 | 0.50 | 77% (48 calls) | 97% | 52% |
| 4 | 0.75 | 0.58 | 77% (57 calls) | 98% | 43% |
| 5 | 0.60 | 0.72 | 83% (63 calls) | 100% | 37% |

## 2. Left vs right bias (all 200, thresholds fixed)

The images lean left (more left than right in our labels), so a rule that leans left would look better than it is.

| Side | We said | Verifier finds it | ... says other | ... says the opposite | Verifier said | Of those, we agree |
| --- | --- | --- | --- | --- | --- | --- |
| left | 78 | 74% | 24% | 1% | 69 | 84% |
| right | 42 | 83% | 17% | 0% | 42 | 83% |

Held-out half only: finds left 73%, right 73%.

**Mirror test** (SSIS re-run on each image flipped left-right): of 111 left/right calls, 97 flip side (87%), 3 keep the same side, 11 become other. 11 images called other become left/right when mirrored.

## 3. Overcast control images

20 prompts ask for overcast, soft light (no clear shadow expected). We gave a side on 0; the verifier gave a side on 4; it matches our 3-way label on 16.

- Our labels: none 19, other 1
- Verifier: other 16, right 3, left 1

## 4. By prompt split (all 200, partly the tune half)

| Split | Images | Same 3-way answer | Verifier left/right calls | Correct | Verifier other | Our other |
| --- | --- | --- | --- | --- | --- | --- |
| control_overcast | 20 | 80% | 4 | 0% | 80% | 100% |
| test_indoor | 16 | 94% | 5 | 80% | 69% | 75% |
| test_new_objects | 16 | 88% | 8 | 100% | 50% | 38% |
| test_new_scenes | 16 | 69% | 9 | 89% | 44% | 19% |
| test_new_wording | 16 | 75% | 9 | 89% | 44% | 31% |
| train | 80 | 78% | 56 | 86% | 30% | 28% |
| train_no_direction | 12 | 83% | 7 | 100% | 42% | 25% |
| train_no_direction_pairs | 8 | 62% | 6 | 67% | 25% | 38% |
| train_pairs | 16 | 69% | 7 | 86% | 56% | 38% |

## 5. Where it goes wrong (all 200)

All 200: kappa 0.66, left/right calls 84% correct (93/111).

- **Wrong side**: 1 images where we saw one side and the verifier the other.
- **Side where we saw none**: 17 images we labelled other (none / unclear / conflict) but the verifier gave a side.
- **Missed**: 26 images where we gave a side and the verifier said other.
- Why it said other / what it used: ok 111, no_pair 76, vertical 13

## 6. Fallback tried: a shape check against soft blobs

Most misfires are a side read from a soft dark blob under the object (overcast, lamp-lit) or from one of
several disagreeing shadows (images we called conflict / unclear). The check drops a pair unless the shadow
sticks out sideways by at least `min_rel_offset` x the object's width. Thresholds otherwise as above.

| min_rel_offset | Tune kappa | Tune left/right | Test kappa | Test left/right | Test: gives a side when we did |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 0.75 | 89% (56) | 0.56 | 78% (55) | 73% |
| 0.1 | 0.74 | 89% (55) | 0.55 | 79% (52) | 69% |
| 0.2 | 0.58 | 87% (45) | 0.55 | 86% (43) | 63% |
| 0.3 | 0.46 | 91% (33) | 0.44 | 85% (34) | 49% |
| 0.5 | 0.29 | 90% (20) | 0.26 | 79% (24) | 32% |

Per-image results: `predictions.jsonl` (label ids only; `data/labelsets/<set>/key.json` has the prompts).
