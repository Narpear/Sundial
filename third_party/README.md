# third_party/

Code from other projects. Clones are not committed; the `*.commit` files record the version used.

| Folder | What | Added by | Environment |
| --- | --- | --- | --- |
| `flow_grpo/` | Flow-GRPO, RL training (Liu et al., NeurIPS 2025) | `setup/setup_train.sh` | `sundial-train` |

SSIS (the shadow detector, Wang et al.) is built inside the Modal image in `sundial/verifier/modal_ssis.py`, or on
AWS / Delta by `cluster/delta/setup_build.sbatch` (`cluster/aws/run.sh build`).
