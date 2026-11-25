"""The lighting reward: SSIS's object-shadow pairs -> one number per image.

Proposal: R = gate * (alpha * R_dir + beta * R_cons) + gamma * R_pref.
Built so far (direction.py): the gate (-1 when SSIS finds no shadow it trusts) and R_dir, the
continuous direction score. sundial/evaluation/reward_vs_labels.py checks R_dir against our labels.
Not built yet: R_cons (do several shadows agree?) and R_pref (image quality).
Assumes a single dominant light (see sundial/data/prompts.py). Standard library only.
"""