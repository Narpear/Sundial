"""The lighting reward: SSIS's object-shadow pairs (and PickScore) -> one number per image.

    R = alpha * R_dir + beta * R_cons + gamma * R_pref;   no trusted pair (gate): R = -1 + gamma * R_pref

    pairs.py        shared helpers for SSIS's pairs (trusted pairs, offsets, the gate)
    direction.py    the gate and R_dir: do the shadows fall on the requested side?
    consistency.py  R_cons: do several shadows lean the same way?
    preference.py   R_pref: standardized PickScore (the model needs torch; the scaling does not)
    config.py       every setting (weights, R_cons mode, R_pref clip); RewardConfig.legacy() = earlier version
    combine.py      the gate and the weights

Assumes a single dominant light (see sundial/data/prompts.py). Standard library only, except PickScorer.
"""
