# SSIS vs human labels (`val_sd35`)

Left / right / other; SSIS says a side when |offset| > 0.1. Images without a final label: 0.

| Compared | Images | Cohen's kappa | Same answer |
| --- | --- | --- | --- |
| **SSIS vs final label** | 240 | **0.48** (95% CI 0.39-0.58) | 68% |
| SSIS vs final label, prompts with a direction | 192 | 0.47 | 66% |
| SSIS vs final label, prompts without a direction | 48 | 0.46 | 75% |
| SSIS vs adithya | 240 | 0.44 | 66% |
| SSIS vs aryaman | 240 | 0.39 | 60% |
| SSIS vs prerana | 240 | 0.45 | 65% |
| adithya vs aryaman | 240 | 0.59 | 73% |
| adithya vs prerana | 240 | 0.67 | 79% |
| aryaman vs prerana | 240 | 0.54 | 70% |
