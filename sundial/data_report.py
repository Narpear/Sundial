"""The prompt-set report (data/prompts/report.md): what is in the prompt set, in plain words.

It shows four things:
1. the splits: what each one is for and how many prompts it has, by light direction;
2. one example sentence for each wording;
3. what varies: which objects, scenes and wordings are used, and how long prompts are;
4. checks that must all pass, each with one sentence on why it matters.
Pure Python (standard library only).
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

from sundial.prompts import (ALL_WORDINGS, CATEGORY, INDOOR_OBJECTS, INDOOR_SCENES, INDOOR_WORDINGS, NEW_OBJECTS,
                             NEW_SCENES, NEW_WORDINGS, SPLITS, TRAIN_OBJECTS, TRAIN_SCENES, TRAIN_WORDINGS,
                             direction_from_text)

MAX_WORDS = 45  # SD3's CLIP text encoders read at most 77 tokens, roughly 55 English words


def n_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z]+", text))


def split_table(rows: list[dict]) -> list[dict]:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    out = []
    for name in SPLITS:
        rs = by.get(name, [])
        out.append({"split": name, "what": SPLITS[name], "prompts": len(rs),
                    "left": sum(r["direction"] == "left" for r in rs),
                    "right": sum(r["direction"] == "right" for r in rs),
                    "no_direction": sum(r["direction"] is None for r in rs)})
    return out


def checks(rows: list[dict]) -> list[dict]:
    """Each check: name, why it matters, passed, and details when it fails."""
    out = []

    def add(name, why, bad):
        out.append({"check": name, "why": why, "passed": not bad, "problems": bad[:10]})

    bad = []
    for r in rows:
        try:
            if direction_from_text(r["prompt"]) != r["direction"]:
                bad.append(r["id"])
        except ValueError:
            bad.append(r["id"])
    add("Every prompt's sentence names the same side as its stored direction",
        "Catches mistakes in the wordings, e.g. a shadow sentence filled in with the light side.", bad)

    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[r["split"]][r["direction"]] += 1
    add("Light from the left and from the right are equally common in every split",
        "Otherwise a model could look good just by always putting the light on one side.",
        [s for s, c in by.items() if c["left"] != c["right"]])

    train = [r for r in rows if r["split"].startswith("train")]
    leaked = sorted({o for r in train for o in r["objects"]} & set(NEW_OBJECTS + INDOOR_OBJECTS)
                    | {r["scene"] for r in train} & set(NEW_SCENES + INDOOR_SCENES)
                    | {r["template"] for r in train} & (set(NEW_WORDINGS) | set(INDOOR_WORDINGS)))
    add("Nothing from the test_new_... or test_indoor splits appears in any training split",
        "Otherwise the 'new' tests would not be new, and would overstate how well the model generalizes.", leaked)

    count = collections.Counter(r["prompt"] for r in rows)
    add("No prompt appears twice", "A repeated prompt would count twice in training or in a test.",
        [p for p, c in count.items() if c > 1])
    ids = collections.Counter(r["id"] for r in rows)
    add("Every prompt has its own id", "Images and labels are linked to prompts by id.",
        [i for i, c in ids.items() if c > 1])

    add(f"Every prompt is at most {MAX_WORDS} words",
        "SD3's text encoders cut off long prompts, and the direction is usually at the end.",
        [r["id"] for r in rows if n_words(r["prompt"]) > MAX_WORDS])

    cells = collections.Counter((r["objects"][0], r["scene"], r["template"], r["direction"])
                                for r in rows if r["split"] == "train")
    expected = len(TRAIN_OBJECTS) * len(TRAIN_SCENES) * len(TRAIN_WORDINGS) * 2
    add("Training uses every object x scene x wording x direction exactly once",
        "So no object, scene or wording gets more weight than another.",
        [] if len(cells) == expected and set(cells.values()) == {1} else [f"{len(cells)} of {expected} combinations"])

    add("Every object belongs to a group", "The report groups objects to show what kinds of things we draw.",
        sorted({o for r in rows for o in r["objects"] if o not in CATEGORY}))
    return out


def examples(rows: list[dict]) -> list[dict]:
    """One example prompt per wording."""
    seen, out = set(), []
    for r in rows:
        if r["template"] not in seen:
            seen.add(r["template"])
            out.append({"wording": r["template"], "about": ALL_WORDINGS[r["template"]][0],
                        "split": r["split"], "prompt": r["prompt"], "direction": r["direction"]})
    return out


def build_report(rows: list[dict], train_file: list[dict] | None = None, composition: dict | None = None) -> dict:
    train = [r for r in rows if r["split"] == "train"]
    obj_count = collections.Counter(o for r in train for o in r["objects"])
    words = [n_words(r["prompt"]) for r in rows]
    groups = collections.defaultdict(list)
    for o in TRAIN_OBJECTS:
        groups[CATEGORY[o]].append(o)
    cks = checks(rows)
    return {
        "n_prompts": len(rows),
        "splits": split_table(rows),
        "examples": examples(rows),
        "objects": {"train": TRAIN_OBJECTS, "new": NEW_OBJECTS, "indoor": INDOOR_OBJECTS, "train_by_group": dict(groups),
                    "times_each_in_train": sorted(set(obj_count.values()))},
        "scenes": {"train": TRAIN_SCENES, "new": NEW_SCENES, "indoor": INDOOR_SCENES},
        "wordings": {k: {"about": v[0], "sentence": v[1]} for k, v in ALL_WORDINGS.items()},
        "prompt_words": {"shortest": min(words), "longest": max(words),
                         "typical": sorted(words)[len(words) // 2]},
        "checks": cks,
        "all_checks_pass": all(c["passed"] for c in cks),
        "training_file": {"n": len(train_file), "with_direction": sum(r["direction"] is not None for r in train_file),
                          "without_direction": sum(r["direction"] is None for r in train_file),
                          **(composition or {})} if train_file is not None else None,
    }


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"] + \
           ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def write_report(report: dict, md_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(report, indent=2))
    R = report
    ok = R["all_checks_pass"]
    L = ["# Prompt set", "",
         f"**{R['n_prompts']} prompts in {len(R['splits'])} splits. "
         f"All checks {'pass' if ok else 'DO NOT pass (see the end)'}.**", "",
         "Every prompt is a short sentence asking for one or two everyday objects, usually with the side "
         "the light comes from. The model trains on the `train` split; the other splits test it or check "
         "the data.", "",
         "**One light.** Every prompt asks for a single dominant light: the sun outdoors, or one lamp in "
         "`test_indoor`. Our reward reads shadow directions and assumes one light, so scenes with several "
         "lights are out of scope and never requested.", "",
         "**Words used below.** *Direction*: the side of the image the sunlight comes from (left or right), "
         "or none if the prompt does not say. *Wording*: the sentence pattern a prompt is built from "
         "(L = it names where the light is, S = it names where the shadow falls, I = indoor with one lamp, "
         "P = two objects, N = no direction, C = overcast). *Split*: a group of prompts with one job.", "",
         "## 1. The splits", ""]
    L += _table(["Split", "What it is for", "Prompts", "Light from left", "Light from right", "No direction"],
                [[f"`{s['split']}`", s["what"], s["prompts"], s["left"], s["right"], s["no_direction"]]
                 for s in R["splits"]])
    L += ["", "## 2. One example per wording", ""]
    L += _table(["Wording", "Split", "Example prompt", "Stored direction"],
                [[e["wording"], f"`{e['split']}`", e["prompt"], e["direction"] or "none"] for e in R["examples"]])
    L += ["", "Note the shadow wordings (S): \"its shadow falls to the right\" is stored as direction "
          "**left**, because the light is on the left. Direction always means the side of the light.", "",
          "## 3. What varies", ""]
    O = R["objects"]
    L += [f"- **Objects in training ({len(O['train'])})**, each used {', '.join(map(str, O['times_each_in_train']))} times:"]
    for g, objs in sorted(O["train_by_group"].items()):
        L.append(f"  - {g}: {', '.join(objs)}")
    L += [f"- **New objects, only in tests ({len(O['new'])})**: {', '.join(O['new'])}",
          f"- **Scenes in training ({len(R['scenes']['train'])})**: {', '.join(R['scenes']['train'])}",
          f"- **New scenes, only in tests ({len(R['scenes']['new'])})**: {', '.join(R['scenes']['new'])}",
          f"- **Indoor test (one lamp)**: objects {', '.join(O['indoor'])}; scenes {', '.join(R['scenes']['indoor'])}",
          f"- **Wordings**: {len(TRAIN_WORDINGS)} in training (half name the light, half the shadow; some say "
          f"'sunlight', some just 'light'), {len(NEW_WORDINGS)} only in tests, {len(INDOOR_WORDINGS)} for the indoor test.",
          f"- **Prompt length**: {R['prompt_words']['shortest']} to {R['prompt_words']['longest']} words, "
          f"typically {R['prompt_words']['typical']}.", "",
          "How varied is this? Deliberately not very: every prompt comes from a handful of sentence patterns, "
          "so that we always know the intended direction. That is why the `test_new_...` splits exist: they "
          "show whether what the model learns carries over to objects, scenes and sentences it never trained on.", ""]
    if R["training_file"]:
        T = R["training_file"]
        L += ["## 4. What the training run reads", "",
              f"`flow_grpo/train_metadata.jsonl`: {T['n']} prompts ({T['with_direction']} with a direction, "
              f"{T['without_direction']} without). Direction dropout: {T.get('direction_dropout', 0)}. "
              f"`flow_grpo/test_metadata.jsonl`: {T.get('n_test', '-')} test prompts the run checks as it trains.", ""]
    L += ["## 5. Checks", ""]
    L += _table(["Check", "Why it matters", "Result"],
                [[c["check"], c["why"], "pass" if c["passed"] else "**FAIL**: " + ", ".join(map(str, c["problems"]))]
                 for c in R["checks"]])
    md_path.write_text("\n".join(L) + "\n")
