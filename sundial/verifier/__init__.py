"""The SSIS shadow verifier: SSISv2 finds object-shadow pairs, a plain-Python rule turns them into
left / right / other.

ssis_detect.py   runs SSISv2 (SSIS environment only: Modal image in modal_app.py)
modal_app.py     the Modal app (same image and pins as the smoke test) -> runs/verifier/<set>/
rule.py          pairs -> left / right / other (pure Python, tested in tests/test_verifier_rule.py)
evaluate.py      tune on half of base200, score on the other half -> data/verifier/<set>/report.md

Later, the training process will talk to SSIS over a local connection because the two environments
cannot be merged.
"""
