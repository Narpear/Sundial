"""(Next step, not built yet.) Runs SSIS in the sundial-verifier environment and returns, for each
image, its object-shadow pairs and the light direction each one implies. The training process talks
to it over a local connection because the two environments cannot be merged.
Validated against the human labels in data/final/base200/ before it is used as a reward.
"""
