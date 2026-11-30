"""Evaluate models on the validation prompts on this machine's GPU (sundial/train/val_eval.py explains the setup).

    SUNDIAL_SSIS_URL=http://127.0.0.1:<port> python scripts/train/eval_val.py --out runs/<name>/val \\
        --model base --model sft=<sft lora dir> --model rl_40=<sft lora dir>+<run>/checkpoints/checkpoint-40/lora

--model TAG[=SFT[+LORA]]: TAG alone = the untrained model; TAG=SFT = the SFT LoRA merged in; TAG=SFT+LORA = an RL
LoRA trained from that SFT model. Without SUNDIAL_SSIS_URL, SSIS runs on Modal (sundial-verifier must be deployed).
Run from the repo root with third_party/flow_grpo importable (cluster/delta/eval.sh sets this up).
Then: python scripts/train/compare_models.py --name <name>/val --models base sft rl_40 ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/flow_grpo")]

from sundial.train import val_eval  # noqa: E402


def parse(spec: str):
    tag, _, paths = spec.partition("=")
    sft, _, lora = paths.partition("+")
    for p in (sft, lora):
        if p and not (Path(p) / "adapter_model.safetensors").exists():
            raise SystemExit(f"--model {spec}: no adapter_model.safetensors in {p}")
    return tag, sft or None, lora or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", action="append", required=True, help="TAG[=SFT[+LORA]], repeatable")
    ap.add_argument("--sets", nargs="+", default=["dir", "nodir"], choices=["dir", "nodir"])
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="val: 240 validation prompts, one seed each; test: 960 test prompts x seeds 1000, 1001")
    ap.add_argument("--no-pickscore", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="skip a model whose scores.csv already exists")
    a = ap.parse_args()
    models = [parse(s) for s in a.model]

    from sundial.train.reward_fn import ssis_client
    ssis = ssis_client()
    pick = None
    if not a.no_pickscore:
        from sundial.reward.preference import PickScorer
        pick = PickScorer(device="cuda")
    rows_of = val_eval.test_rows if a.split == "test" else val_eval.val_rows
    sets = {"dir": (a.out, rows_of()), "nodir": (a.out / "nodir", rows_of(nodir=True))}
    for s in a.sets:
        folder, rows = sets[s]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pipe = val_eval.load_pipeline()
    for tag, sft, lora in models:
        todo = [s for s in a.sets if not (a.skip_existing and (sets[s][0] / tag / "scores.csv").exists())]
        if not todo:
            print(f"[eval] {tag}: already done", flush=True)
            continue
        t = time.time()
        val_eval.set_model(pipe, sft, lora)
        for s in todo:
            folder, rows = sets[s]
            val_eval.evaluate(pipe, rows, folder / tag, ssis, pick)
        (a.out / tag).mkdir(parents=True, exist_ok=True)
        (a.out / tag / "model.json").write_text(json.dumps({"tag": tag, "sft": sft, "lora": lora}) + "\n")
        print(f"[eval] {tag}: {', '.join(todo)} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
