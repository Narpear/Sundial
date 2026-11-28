"""The prompt sets for training runs, built from data/prompts/flow_grpo (train / val), all with seed 0.

    python -m sundial.train.datasets overfit /tmp/ds      # writes /tmp/ds/{train,test}_metadata.jsonl

full     every training prompt; full val (240)
smoke    8 prompts of each kind; full val                                   (pipeline check)
check    200 training prompts in the full set's mix (72% left/right 1 object, 8% 2 objects, 16% no direction
         1 object, 4% 2 objects); 5 val prompts per val block (50, 20% no direction)
pairs    matched pairs: 4 scenes (one-object training prompts, one per phrasing x indoor/outdoor), each asked
         twice, identical except for the direction word ("...from the left" / "...from the right"); evaluated
         on the same 8 prompts x 4 noises. Tests whether training can make the model obey the word itself:
         a general drift moves both versions the same way, only obeying the word moves them apart.
overfit  8 left/right one-object training prompts (4 lit from the left, 4 from the right); evaluated on the
         SAME 8 prompts with 4 different starting noises each (32 images). Tests whether direction can be
         learned at all: not generalization.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

KINDS = ("train_single", "train_pairs", "train_nodir_single", "train_nodir_pairs")
SRC = Path(__file__).resolve().parents[2] / "data/prompts/flow_grpo"
OVERFIT_COPIES = 4


def _read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def _shuffled(rows: list[dict]) -> list[dict]:
    rows = list(rows)
    random.Random(0).shuffle(rows)
    return rows


_SWAP = {"left": "right", "right": "left"}


def swap_direction(row: dict) -> dict:
    """The same prompt with the other side: every "left"/"right" swapped, and the requested direction flipped."""
    text = re.sub(r"\b(left|right)\b", lambda m: _SWAP[m.group(1)], row["prompt"])
    return {**row, "prompt": text, "direction": _SWAP[row["direction"]], "id": row["id"] + "-swap",
            "pair_of": row["id"]}


def build(kind: str, dst: Path, src: Path = SRC) -> Path:
    train, val = _read(src / "train_metadata.jsonl"), _read(src / "test_metadata.jsonl")
    if kind == "full":
        tr, te = train, val
    elif kind == "smoke":
        tr = [r for k in KINDS for r in _shuffled([r for r in train if r["block"] == k])[:8]]
        te = val
    elif kind == "check":
        tr = [r for k in KINDS for r in _shuffled([r for r in train if r["block"] == k])
              [:round(200 * sum(r["block"] == k for r in train) / len(train))]]
        te = [r for b in sorted({r["block"] for r in val}) for r in _shuffled([r for r in val if r["block"] == b])[:5]]
    elif kind == "pairs":
        picked, seen = [], set()
        for r in _shuffled([r for r in train if r["block"] == "train_single" and r["direction"] == "left"]):
            key = (r["phrasing"], r["setting"])
            if key not in seen and len(re.findall(r"\b(left|right)\b", r["prompt"])) == 1:
                seen.add(key)
                picked.append({**r, "pair_of": r["id"]})
            if len(picked) == 4:
                break
        tr = picked + [swap_direction(r) for r in picked]
        te = [{**r, "id": f"{r['id']}-n{k}", "train_id": r["id"]} for k in range(OVERFIT_COPIES) for r in tr]
    elif kind == "overfit":
        single = _shuffled([r for r in train if r["block"] == "train_single"])
        tr = [r for d in ("left", "right") for r in [x for x in single if x["direction"] == d][:4]]
        # same prompts, different ids: each copy is a separate eval image with its own starting noise
        te = [{**r, "id": f"{r['id']}-n{k}", "train_id": r["id"]} for k in range(OVERFIT_COPIES) for r in tr]
    else:
        raise ValueError(f"unknown dataset kind {kind!r}")
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", tr), ("test", te)):
        (dst / f"{name}_metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return dst


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m sundial.train.datasets {full,smoke,check,pairs,overfit} <out dir>")
    d = build(sys.argv[1], Path(sys.argv[2]))
    print(f"{d}: {sum(1 for _ in open(d / 'train_metadata.jsonl'))} train, "
          f"{sum(1 for _ in open(d / 'test_metadata.jsonl'))} test prompts")
