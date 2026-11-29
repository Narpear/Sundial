# VLM judge (Qwen/Qwen2.5-VL-7B-Instruct) vs human labels: val_sd35

4 questions per image (light / shadow wording, original / mirrored), averaged; light_score = P(right) - P(left).

| Check | Result |
| --- | --- |
| Side agrees with people, unanimous images | 93% (86/92) |
| Side agrees with people, all images where the majority saw a side | 89% (117/132) |
| r_vlm > 0.1 matches 'people say prompt followed' (left/right prompts, label left/right/none) | 74% (112/151) |
| Spearman: r_vlm vs share of annotators who saw the requested side (192 prompts) | 0.61 |
| Says 'shadow' where people said none | 89% (55/62) |
| Speed on L40S (4 questions) | 0.37 s per image; model load 18 s |

SSIS on the same images: 88% on the unanimous images (data/verifier/val_sd35/).
