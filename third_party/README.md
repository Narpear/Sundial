# third_party/

Code from other projects, cloned here by the setup scripts and NOT committed (only this README and
the `*.commit` files are). The `.commit` files record the exact version we use: commit them, so all
three of us run the same code.

| Folder | What | Added by | Environment |
| --- | --- | --- | --- |
| `flow_grpo/` | Flow-GRPO, the RL training code (Liu et al., NeurIPS 2025) | `envs/setup_train.sh` | `sundial-train` |
| `SSIS/` | SSIS, the instance shadow detector (Wang et al.) | `envs/setup_verifier.sh` | `sundial-verifier` |
