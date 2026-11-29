# AI labels vs human labels vs SSIS (`val_sd35`)

AI labels: `labels.txt` (250 blind images, the same images and instructions the three of us had). Human labels:
`data/final/val_sd35/final_labels.jsonl`. SSIS: `results/val_sd35/pairs.jsonl`, scored as in `kappa.md` (confidence
0.3, mirror retry, a side when |offset| > 0.1 object widths); "@0.3" = the 0.3-width clear-side cutoff of the SFT
data and the experiments report. Kappa over left / right / other (none, unclear, conflict, no majority = other).

| Compared | Images | Cohen's kappa (95% CI) | Same answer |
|---|---|---|---|
| AI vs final human label | 240 | 0.45 (0.35-0.54) | 67% |
| SSIS vs final human label | 240 | 0.47 (0.37-0.56) | 66% |
| AI vs SSIS | 240 | 0.36 (0.27-0.45) | 60% |
| SSIS @0.3 vs final human label | 240 | 0.34 (0.25-0.44) | 60% |
| AI vs final, prompts with a direction | 192 | 0.41 (0.30-0.51) | 62% |
| AI vs final, prompts without a direction | 48 | 0.56 (0.28-0.81) | 83% |
| AI vs adithya / aryaman / prerana | 240 | 0.51 / 0.31 / 0.41 | 71% / 55% / 64% |
| People vs each other (kappa.md) | 240 | 0.54-0.67 | 70-79% |

## When it names a side

| Judge | Names a side (of 240) | Same side as people / opposite (images where people named a side) |
|---|---|---|
| AI | 76 | 63 / 2 (97%) |
| SSIS | 141 | 92 / 7 (93%) |
| SSIS @0.3 | 78 | 56 / 3 (95%) |

92 images where all three people chose the same side: AI 54 same, 0 opposite, 38 no side; SSIS 74 same, 3 opposite,
15 no side; SSIS @0.3 46 same, 1 opposite, 45 no side.

## Final human label (rows) vs AI (columns)

| human \ AI | left | right | none | unclear | conflict |
|---|---|---|---|---|---|
| left (88) | 36 | 2 | 19 | 30 | 1 |
| right (44) | 0 | 27 | 9 | 8 | 0 |
| none (62) | 1 | 0 | 54 | 7 | 0 |
| unclear (28) | 3 | 3 | 11 | 11 | 0 |
| conflict (4) | 2 | 1 | 0 | 1 | 0 |
| no majority (14) | 1 | 0 | 9 | 4 | 0 |

## AI vs SSIS

- Both name a side on 63 images; they disagree on 5.
- On the 63 images where the AI and people agree on a side, SSIS agrees on 54, gives no side on 7, and the opposite
  side on 2.
- The AI gave the same label to all 10 repeated images.
