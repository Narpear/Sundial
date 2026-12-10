# Prompts

[← Main page](../../README.md) · design and splits: [DATA.md](../../DATA.md) · balance and checks: [report](../../data/prompts/report.md)

The prompt set is in git, so you normally run nothing here. Environment: `sundial-data`.

```bash
python scripts/data/build_prompts.py
```

It deletes and rewrites `data/prompts/` and stops if a check fails. Do not run it with changed factors once training
has started, or after images were made: the images and results would no longer match the prompts.

| File in `data/prompts/` | Prompts | Use |
| --- | --- | --- |
| `train.jsonl` | 3,000 | training, LGTM probe and tune |
| `val.jsonl` | 240 (192 ask for a side, 48 do not) | choosing settings; the human-labelled images (`val_sd35`) |
| `test.jsonl` | 960 (768 ask for a side, 192 do not) | final results only |
| `flow_grpo/train_metadata.jsonl`, `test_metadata.jsonl` | = train, = **val** | what Flow-GRPO reads |

| Option | Default | |
| --- | --- | --- |
| `--out` | `data/prompts` | **replaced**: use a new folder to try something |
| `--seed` | as committed | |
