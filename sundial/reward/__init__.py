"""(Next step, not built yet.) The lighting reward: shadow measurements -> one number per image.

Plan, from the proposal: R = gate * (alpha * R_dir + beta * R_cons) + gamma * R_pref, where R_dir
compares the measured light side with the requested one, R_cons checks that shadows agree, the
gate handles images with no readable shadow, and R_pref is a small image-quality term.
Assumes a single dominant light (see sundial/prompts.py). Runs in the sundial-train environment.
"""
