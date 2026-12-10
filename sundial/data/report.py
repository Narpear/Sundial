"""The prompt-set report (data/prompts/report.md) and the checks the build must pass. Standard library only."""
from __future__ import annotations

import collections
import json
from pathlib import Path

from sundial.data.prompts import (BLOCKS, DIR_WORDINGS, HELD_PAIRS, N_TEST, N_VAL, NODIR_WORDINGS, OBJECTS, SCENES,
                             SOURCES, TEST_BLOCKS, TRAIN_SIZES, direction_from_text, held, seen, unseen_factors)

# what each block must hold out (sorted list of unseen factors); ood_nodir rows have exactly one of three
EXPECTED_UNSEEN = {
    "train_single": [[]], "train_pairs": [[]], "train_nodir_single": [[]], "train_nodir_pairs": [[]],
    "id_single": [["combination"]], "id_pairs": [["combination"]], "id_nodir": [["combination"]],
    "new_object": [["object"]], "new_scene": [["scene"]], "new_source": [["source"]],
    "new_wording": [["wording"]], "all_new": [["object", "scene", "source", "wording"]],
    "ood_pairs": [["object"]], "ood_nodir": [["object"], ["scene"], ["wording"]],
}


def n_words(text: str) -> int:
    return len(text.split())


def size_table(rows: list[dict]) -> list[dict]:
    c = collections.Counter((r["block"], r["split"]) for r in rows)
    return [{"block": b, "group": BLOCKS[b][0], "what": BLOCKS[b][1], "train": c[(b, "train")],
             "val": c[(b, "val")], "test": c[(b, "test")]} for b in BLOCKS]


def balance_table(rows: list[dict]) -> list[dict]:
    out = []
    for b in BLOCKS:
        for split in ("train", "val", "test"):
            rs = [r for r in rows if r["block"] == b and r["split"] == split]
            if not rs:
                continue
            out.append({"block": b, "split": split, "n": len(rs),
                        "left": sum(r["direction"] == "left" for r in rs),
                        "right": sum(r["direction"] == "right" for r in rs),
                        "none": sum(r["direction"] is None for r in rs),
                        "light_worded": sum(r["phrasing"] == "light" for r in rs),
                        "shadow_worded": sum(r["phrasing"] == "shadow" for r in rs),
                        "outdoor": sum(r["setting"] == "outdoor" for r in rs),
                        "indoor": sum(r["setting"] == "indoor" for r in rs),
                        "objects": len({o for r in rs for o in r["objects"]}),
                        "scenes": len({r["scene"] for r in rs})})
    return out


def checks(rows: list[dict]) -> list[dict]:
    """Every check: name, why it matters, passed, and up to 5 problems."""
    train = [r for r in rows if r["split"] == "train"]
    out = []

    def add(name, why, problems):
        out.append({"name": name, "why": why, "passed": not problems, "problems": problems[:5],
                    "n_problems": len(problems)})

    dup = [t for t, n in collections.Counter(r["prompt"] for r in rows).items() if n > 1]
    add("no prompt appears twice", "a prompt in two parts (e.g. train and test) would leak", dup)
    add("ids are unique", "files refer to prompts by id",
        [i for i, n in collections.Counter(r["id"] for r in rows).items() if n > 1])
    held_vals = set(held(OBJECTS)) | set(held(SCENES)) | set(held(SOURCES)) | set(held(DIR_WORDINGS)) | \
        set(held(NODIR_WORDINGS))
    add("training uses no held-out value", "held-out objects, scenes, sources and wordings must stay unseen",
        [r["id"] for r in train if held_vals & ({*r["objects"], r["scene"], r["source"], r["wording"]})])
    add("training uses no held-out object-scene pair", "otherwise the ID test would not be new",
        [r["id"] for r in train if any((o, r["scene"]) in HELD_PAIRS for o in r["objects"])])
    missing = []
    for name, vals, field in (("object", seen(OBJECTS), "objects"), ("scene", seen(SCENES), "scene"),
                              ("source", seen(SOURCES), "source"), ("wording", seen(DIR_WORDINGS), "wording"),
                              ("wording", seen(NODIR_WORDINGS), "wording")):
        present = {x for r in train for x in (r[field] if field == "objects" else [r[field]])}
        missing += [f"{name}: {v}" for v in vals if v not in present]
    add("every seen value appears in training", "a value that is never trained on is not 'seen'", missing)
    wrong = []
    for r in rows:
        u = unseen_factors(r["objects"], r["scene"], r["wording"], r["source"])
        if u != r["unseen"] or sorted(u) not in EXPECTED_UNSEEN[r["block"]]:
            wrong.append(f"{r['id']}: {u}")
    add("each block holds out exactly what it says", "so each test block measures one thing", wrong)
    unbalanced = []
    for t in balance_table(rows):
        if t["none"] == 0 and (t["left"] != t["right"] or t["light_worded"] != t["shadow_worded"]):
            unbalanced.append(f"{t['block']}/{t['split']}: L{t['left']} R{t['right']} "
                              f"light{t['light_worded']} shadow{t['shadow_worded']}")
    add("directional blocks are balanced", "left = right and light-worded = shadow-worded in every block",
        unbalanced)
    bad_dir = []
    for r in rows:
        try:
            if direction_from_text(r["prompt"]) != r["direction"]:
                bad_dir.append(r["id"])
        except ValueError as e:
            bad_dir.append(f"{r['id']}: {e}")
    add("the sentence says the stored direction", "the reward trusts the stored direction", bad_dir)
    sizes = []
    for b, n in TRAIN_SIZES.items():
        got = sum(r["block"] == b and r["split"] == "train" for r in rows)
        if got != n:
            sizes.append(f"{b}/train: {got} != {n}")
    for b in TEST_BLOCKS:
        for split, n in (("test", N_TEST), ("val", N_VAL)):
            got = sum(r["block"] == b and r["split"] == split for r in rows)
            if got != n:
                sizes.append(f"{b}/{split}: {got} != {n}")
    add("sizes are as designed", "every block has its planned size", sizes)
    return out


def build_report(rows: list[dict]) -> dict:
    return {"n_prompts": len(rows), "splits": dict(collections.Counter(r["split"] for r in rows)),
            "sizes": size_table(rows), "balance": balance_table(rows), "checks": checks(rows),
            "words": {"min": min(n_words(r["prompt"]) for r in rows),
                      "max": max(n_words(r["prompt"]) for r in rows),
                      "mean": round(sum(n_words(r["prompt"]) for r in rows) / len(rows), 1)},
            "examples": {b: next(r["prompt"] for r in rows if r["block"] == b) for b in BLOCKS}}


def _vocab_lines() -> list[str]:
    def fmt(d):
        return ", ".join(seen(d)) + " | " + ", ".join(held(d))
    return ["| Factor | Seen (train) | Held out (test only) |", "| --- | --- | --- |",
            f"| Objects ({len(OBJECTS)}) | {fmt(OBJECTS)} |",
            f"| Scenes ({len(SCENES)}) | {fmt(SCENES)} |",
            f"| Light sources ({len(SOURCES)}) | {fmt(SOURCES)} |",
            f"| Wordings with a side ({len(DIR_WORDINGS)}) | {fmt(DIR_WORDINGS)} |",
            f"| Wordings with no side ({len(NODIR_WORDINGS)}) | {fmt(NODIR_WORDINGS)} |",
            f"| Object-scene pairs | all other seen pairs | {len(HELD_PAIRS)} seen pairs (ID test) |"]


def render(R: dict) -> str:
    s = R["splits"]
    L = ["# Prompt set", "",
         f"**{R['n_prompts']} prompts**: {s.get('train', 0)} train, {s.get('val', 0)} validation, "
         f"{s.get('test', 0)} test. Prompts are {R['words']['min']}-{R['words']['max']} words long "
         f"(mean {R['words']['mean']}). DATA.md explains the design.", "",
         "**Checks: " + ("all pass" if all(c["passed"] for c in R["checks"]) else "SOME FAIL (see section 4)") + "**",
         "", "## 1. Factors", "", *_vocab_lines(), "",
         "## 2. Blocks", "", "| Block | Group | What it tests | Train | Val | Test |", "| --- | --- | --- | --- | --- | --- |"]
    for t in R["sizes"]:
        L.append(f"| `{t['block']}` | {t['group']} | {t['what']} | {t['train'] or ''} | {t['val'] or ''} | "
                 f"{t['test'] or ''} |")
    L += ["", "## 3. Balance", "",
          "| Block | Split | Prompts | Left / right / none | Light- / shadow-worded | Outdoor / indoor | Objects | Scenes |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t in R["balance"]:
        L.append(f"| `{t['block']}` | {t['split']} | {t['n']} | {t['left']} / {t['right']} / {t['none']} | "
                 f"{t['light_worded']} / {t['shadow_worded']} | {t['outdoor']} / {t['indoor']} | "
                 f"{t['objects']} | {t['scenes']} |")
    L += ["", "## 4. Checks", "", "| Check | Why | Result |", "| --- | --- | --- |"]
    for c in R["checks"]:
        res = "PASS" if c["passed"] else f"FAIL ({c['n_problems']}): " + "; ".join(map(str, c["problems"]))
        L.append(f"| {c['name']} | {c['why']} | {res} |")
    L += ["", "## 5. One example per block", ""]
    L += [f"- `{b}`: \"{p}\"" for b, p in R["examples"].items()]
    return "\n".join(L) + "\n"


def write_report(R: dict, out_dir: Path) -> None:
    (Path(out_dir) / "report.json").write_text(json.dumps(R, indent=2))
    (Path(out_dir) / "report.md").write_text(render(R))