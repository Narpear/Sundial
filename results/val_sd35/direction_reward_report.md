# Direction reward vs our labels

## Summary

- **Decision: DOES NOT PASS** both checks (0 of 2 pass).
- 240 labelled images (192 prompts ask for a direction, 48 do not). Nothing was tuned on them, so all count as test images. SSIS confidence cutoff: 0.5.

## How to read this

- **Measured score**: where the shadows say the light comes from, from -1 (clearly left) through 0 (no side) to +1 (clearly right). See `sundial/reward/direction.py`.
- **Our vote score**: the same scale from our three labels: +1/3 for each person who saw light from the right, -1/3 for each who saw it from the left, 0 for none / unclear / conflict.
- **Rank correlation (Spearman)**: 1 = the two scores put the images in exactly the same order, 0 = unrelated.

## 1. Checks

| Check | Result | Details | Rule | Status |
| --- | --- | --- | --- | --- |
| Clear images: points the same way as all labellers | 74% | 68 of 92; SSIS found no shadow in 18; of the 74 where it found one, 68 point the same way | PASS at 90% or more | **FAIL** |
| Spectrum: rank correlation with our vote score | 0.57 | 240 images | PASS at 0.6 or more | **FAIL** |

## 2. Does the measurement grow with how clearly we saw a side?

| People who saw a side | Images | Average size of the measured score |
| --- | --- | --- |
| 0 | 59 | 0.07 |
| 1 | 43 | 0.11 |
| 2 | 43 | 0.18 |
| 3 | 95 | 0.32 |

## 3. Does SSIS find a shadow?

- When we saw a side (final label left or right): SSIS found a shadow in 101 of 132. The rest get the no-shadow reward (-1) even though they may be correct.
- When we saw no side: SSIS found no shadow in 61 of 108; in the others it usually measures a shadow near 0 (a blob under the object).

## 4. Mirror test

On the left-right flipped images, the measured offset changes sign in 118 of 131 images (correlation with the original, sign reversed: 0.85). This shows the measurement reads the image rather than defaulting to a side.

## 5. Average R_dir by our final label (prompts that ask for a direction)

| Our final label | Images | Average R_dir |
| --- | --- | --- |
| follows the prompt | 51 | 0.35 |
| opposite side | 39 | -0.32 |
| no clear side | 34 | 0.05 |

R_dir should be clearly positive for 'follows the prompt', negative for 'opposite side' and near 0 for 'no clear side'. Images with no shadow found are not in this table: they get -1.
