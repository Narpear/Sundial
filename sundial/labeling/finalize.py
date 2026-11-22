"""Turn everyone's labels into final labels, and report how much we can trust them.

HOW A FINAL LABEL IS CHOSEN (for each of the 200 images; hidden repeats are only used for checks)
1. If the team decided the image together (adjudication), that decision is final.
2. If at least 2 of the 3 people gave the same label, that label is final.
3. Otherwise, if at least 2 of 3 agree there is no clear left or right (they said none, unclear
   or conflict, in any mix), the final label is "other".
4. Otherwise (e.g. left, right, none) the team looks at the image together (`make adjudicate`).

"Simple" labels: for agreement and accuracy we only ask: left, right, or other (no clear side)?
That is the distinction training needs; none / unclear / conflict are details within "other".

WHAT THE REPORT ANSWERS
- Do we agree enough to trust the labels? Headline: Fleiss' kappa on the simple labels.
- Is anyone labelling differently or inconsistently? Each person vs the other two, and repeats.
- What are the final labels?
- What do they say about the untuned SD3.5 images? How often the image follows the requested
  direction, overall and per kind of prompt.
Every run deletes and rewrites data/final/<set>/. The labels themselves are never touched.
"""
from __future__ import annotations

import collections
import json
import shutil
import statistics
from pathlib import Path

from sundial.labeling import LABELS, simple
from sundial.labeling.agreement import cohen_kappa, counts_table, fleiss_kappa, interpret, wilson_ci
from sundial.labeling.labelset import load_key
from sundial.labeling.store import load_adjudication, load_all
from sundial.labeling.labelset import group_of
from sundial.prompts import BLOCKS

SIMPLE = ("left", "right", "other")
KAPPA_GOOD, KAPPA_MIN = 0.6, 0.4
PERSON_GOOD, PERSON_MIN = 0.85, 0.70


def decide(labels: list[str], team: str | None = None) -> tuple[str | None, str]:
    """(final label or None, how it was decided)."""
    if team is not None:
        return team, "team_decision"
    if not labels:
        return None, "unlabelled"
    top, n = collections.Counter(labels).most_common(1)[0]
    if n == len(labels):
        return top, "unanimous"
    if n > len(labels) / 2:
        return top, "majority"
    top_s, n_s = collections.Counter(simple(l) for l in labels).most_common(1)[0]
    if n_s > len(labels) / 2:
        return top_s, "majority_other"
    return None, "needs_team_decision"


def progress(set_dir: Path, labels_dir: Path) -> dict:
    """{person: {done, total, median_sec, last_ts, unreadable_lines}}"""
    key = load_key(set_dir)
    labels, full, bad = load_all(labels_dir)
    out = {}
    for who, cur in full.items():
        secs = [e["sec"] for e in cur.values() if e.get("sec") is not None]
        out[who] = {"done": sum(i in key for i in cur), "total": len(key), "unreadable_lines": bad[who],
                    "median_sec": statistics.median(secs) if secs else None,
                    "last_ts": max((e["ts"] for e in cur.values()), default=None)}
    return out


def _share(flags) -> float | None:
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def _rate(rows) -> dict:
    k = sum(r["follows_prompt"] for r in rows)
    lo, hi = wilson_ci(k, len(rows))
    return {"n": len(rows), "follows": k, "share": k / len(rows) if rows else None, "range": [lo, hi]}


def _grade(value, good, minimum):
    if value is None:
        return "n/a"
    return "PASS" if value >= good else "WARN" if value >= minimum else "FAIL"


def finalize(set_dir: Path, labels_dir: Path, out_dir: Path, people: list[str] | None = None,
             allow_incomplete: bool = False) -> dict:
    set_dir, labels_dir, out_dir = Path(set_dir), Path(labels_dir), Path(out_dir)
    key = load_key(set_dir)
    labels, full, _ = load_all(labels_dir)
    team = load_adjudication(labels_dir)
    if people:
        missing = sorted(set(people) - set(labels))
        if missing:
            raise ValueError(f"no labels yet from {missing}")
        labels = {p: labels[p] for p in people}
    people = sorted(labels)
    if len(people) < 2:
        raise ValueError(f"need labels from at least 2 people, found {people}")
    unfinished = {p: f"{sum(i in key for i in labels[p])}/{len(key)}" for p in people
                  if sum(i in key for i in labels[p]) < len(key)}
    if unfinished and not allow_incomplete:
        raise ValueError(f"not everyone has finished: {unfinished} (use --allow-incomplete for a preview)")

    originals = sorted(i for i, v in key.items() if v["kind"] == "original")
    by_all = [i for i in originals if all(i in labels[p] for p in people)]

    # ---- 1. agreement
    simple_items = [[simple(labels[p][i]) for p in people] for i in by_all]
    kappa = fleiss_kappa(counts_table(simple_items, list(SIMPLE)))["kappa"] if by_all else None
    all_same_simple = _share(len(set(x)) == 1 for x in simple_items)
    all_same_exact = _share(len({labels[p][i] for p in people}) == 1 for i in by_all)
    pairs = []
    for a in range(len(people)):
        for b in range(a + 1, len(people)):
            pa = [simple(labels[people[a]][i]) for i in by_all]
            pb = [simple(labels[people[b]][i]) for i in by_all]
            pairs.append({"pair": f"{people[a]} & {people[b]}", "agree": _share(x == y for x, y in zip(pa, pb)),
                          "kappa": cohen_kappa(pa, pb)})

    # ---- 2. each person
    person = {}
    for p in people:
        mine = labels[p]
        vs_others = []
        for i in originals:
            others = {simple(labels[o][i]) for o in people if o != p and i in labels[o]}
            if i in mine and len(others) == 1:
                vs_others.append(simple(mine[i]) == others.pop())
        repeats = [mine[i] == mine[v["source_label_id"]] for i, v in key.items()
                   if v["kind"] == "repeat" and i in mine and v["source_label_id"] in mine]
        secs = [e["sec"] for i, e in full[p].items() if e.get("sec") is not None]
        person[p] = {"labelled": sum(i in key for i in mine), "matches_others": _share(vs_others),
                     "n_compared": len(vs_others), "repeats_same": sum(repeats), "n_repeats": len(repeats),
                     "median_sec": statistics.median(secs) if secs else None,
                     "mix": dict(collections.Counter(mine[i] for i in originals if i in mine))}

    # ---- 3. final labels
    final, to_team = [], []
    for i in originals:
        given = {p: labels[p][i] for p in people if i in labels[p]}
        label, how = decide(list(given.values()), team.get(i))
        v = key[i]
        final.append({"label_id": i, "final_label": label, "decided_by": how, "labels": given,
                      **{f: v[f] for f in ("source_image_id", "prompt_id", "prompt", "direction", "split",
                                           "template", "phrasing", "objects", "scene", "expects_shadow", "seed")},
                      **{f: v.get(f) for f in ("block", "setting", "source")},  # v2 prompts only
                      "follows_prompt": (label == v["direction"]) if (label and v["direction"]) else None})
        if how == "needs_team_decision":
            to_team.append({"image_id": i, "labels": given})

    # ---- 4. what it says about SD3.5
    done = [r for r in final if r["final_label"] is not None]
    directed = [r for r in done if r["direction"]]
    by_split = {s: _rate([r for r in directed if group_of(r) == s]) for s in sorted({group_of(r) for r in directed})}
    by_kind = {k: _rate([r for r in directed if r["phrasing"] == k]) for k in ("light", "shadow")
               if any(r["phrasing"] == k for r in directed)}
    no_dir = [r for r in done if r["direction"] is None and r["expects_shadow"] is not False]
    overcast = [r for r in done if r["expects_shadow"] is False]  # v1 prompts only
    sd = {"directed": _rate(directed), "by_split": by_split, "by_kind": by_kind,
          "directed_labels": dict(collections.Counter(simple(r["final_label"]) for r in directed)),
          "no_direction_clear_side": _share(simple(r["final_label"]) != "other" for r in no_dir),
          "n_no_direction": len(no_dir),
          "overcast_no_clear_side": _share(simple(r["final_label"]) == "other" for r in overcast),
          "n_overcast": len(overcast)}

    checks = [{"check": "We agree enough (Fleiss' kappa on left/right/other)",
               "value": None if kappa is None else round(kappa, 2), "is_kappa": True,
               "rule": f"PASS at {KAPPA_GOOD} or more, FAIL below {KAPPA_MIN}", "status": _grade(kappa, KAPPA_GOOD, KAPPA_MIN),
               "fix": "Do another practice round, agree on the hard cases, and relabel."}]
    for p, s in person.items():
        checks.append({"check": f"{p} matches the other two (where they agree)", "value": s["matches_others"],
                       "rule": f"PASS at {PERSON_GOOD:.0%} or more", "status": _grade(s["matches_others"], PERSON_GOOD, PERSON_MIN),
                       "fix": "Compare a few images together. Near 0% on left/right images means left and right are swapped (labelling the shadow side)."})
        rep = s["repeats_same"] / s["n_repeats"] if s["n_repeats"] else None
        checks.append({"check": f"{p} gives repeated images the same label", "value": rep,
                       "rule": f"PASS at {PERSON_GOOD:.0%} or more (only {s['n_repeats']} repeats)",
                       "status": _grade(rep, PERSON_GOOD, PERSON_MIN),
                       "fix": "Labels drift for the same image: slow down and re-read the rules."})
    n_open = sum(r["decided_by"] in ("needs_team_decision", "unlabelled") for r in final)
    checks.append({"check": "Every image has a final label", "value": n_open, "rule": "PASS at 0 left",
                   "status": "PASS" if n_open == 0 else "FAIL", "fix": "Run `make adjudicate`, then `make finalize` again."})

    model = json.loads((set_dir / "set.json").read_text()).get("model", "the model") if (set_dir / "set.json").exists() else "the model"
    result = {"set": set_dir.name, "model": model, "people": people, "n_images": len(originals), "n_labelled_by_all": len(by_all),
              "unfinished": unfinished, "kappa": kappa, "kappa_reading": interpret(kappa) if kappa is not None else "n/a",
              "all_same_simple": all_same_simple, "all_same_exact": all_same_exact, "pairs": pairs,
              "person": person, "decided_by": dict(collections.Counter(r["decided_by"] for r in final)),
              "final_labels": dict(collections.Counter(r["final_label"] for r in final)), "sd35": sd,
              "checks": checks, "n_needs_team_decision": len(to_team)}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    with (out_dir / "final_labels.jsonl").open("w") as f:
        for r in final:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    (out_dir / "to_adjudicate.json").write_text(json.dumps(to_team, indent=1))
    (out_dir / "report.json").write_text(json.dumps(result, indent=2))
    (out_dir / "report.md").write_text(render(result))
    return result


# ------------------------------------------------------------------ the report

def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def render(R: dict) -> str:
    sd = R["sd35"]
    d = sd["directed"]
    status = [c["status"] for c in R["checks"]]
    overall = "FAIL" if "FAIL" in status else "WARN" if "WARN" in status else "PASS"
    L = [f"# Final labels for `{R['set']}`", ""]
    if R["unfinished"]:
        L += [f"> **Preview only.** Not everyone has finished: {R['unfinished']}.", ""]
    kappa_s = "-" if R["kappa"] is None else f"{R['kappa']:.2f}"
    L += ["## Summary", "",
          f"- **Labelled by**: {', '.join(R['people'])} ({R['n_images']} images each, plus hidden repeats).",
          f"- **Do we agree?** Kappa = {kappa_s} ({R['kappa_reading']}). All {len(R['people'])} of us gave the same "
          f"left/right/other answer on {pct(R['all_same_simple'])} of images.",
          f"- **Final labels**: {_decided_sentence(R['decided_by'])}",
          f"- **Images from {R['model']} follow the requested light direction in {pct(d['share'])} of cases** "
          f"({d['follows']} of {d['n']}; the true rate is likely between {pct(d['range'][0])} and {pct(d['range'][1])}).",
          f"- **All checks**: {overall}" + ("" if overall == "PASS" else " (see section 2)"), "",
          "## How to read this", "",
          "- **Left / right / other.** For agreement and accuracy we only ask whether the light comes from the "
          "left, the right, or neither clearly (none, unclear or conflict all count as *other*).",
          "- **Kappa** measures agreement after removing the agreement you would get by luck: 1 is perfect, 0 is "
          "no better than guessing. Above 0.6 is usually called substantial, above 0.8 almost perfect. We use "
          "Fleiss' kappa, the version for three or more people.",
          "- **\"Likely between\"** is a 95% confidence range: with this many images, the true rate for this "
          "kind of prompt probably lies in that range. Fewer images, wider range.",
          "- **Final label** = what at least 2 of 3 said; images with no majority are decided by the team together.", "",
          "## 1. Do we agree?", ""]
    L += _table(["Pair", "Same left/right/other answer", "Kappa"],
                [[p["pair"], pct(p["agree"]), "-" if p["kappa"] != p["kappa"] else f"{p['kappa']:.2f}"] for p in R["pairs"]])
    L += ["", f"Everyone gave exactly the same label (all five options) on {pct(R['all_same_exact'])} of images. "
          "Lower is normal: people often differ on none vs unclear, which does not matter for training.", "",
          "## 2. Checks", ""]
    L += _table(["Check", "Result", "Rule", "Status", "If not PASS"],
                [[c["check"], _fmt_value(c["value"], c.get("is_kappa")), c["rule"], f"**{c['status']}**",
                  "" if c["status"] in ("PASS", "n/a") else c["fix"]] for c in R["checks"]])
    L += ["", "## 3. Each person", ""]
    L += _table(["Person", "Labelled", "Matches the other two", "Repeats labelled the same", "Typical seconds per image",
                 "Labels given (left / right / none / unclear / conflict)"],
                [[p, s["labelled"], pct(s["matches_others"]), f"{s['repeats_same']} of {s['n_repeats']}",
                  "-" if s["median_sec"] is None else f"{s['median_sec']:.1f}",
                  " / ".join(str(s["mix"].get(l, 0)) for l in LABELS)] for p, s in R["person"].items()])
    L += ["", "## 4. Final labels", ""]
    L += _table(["Final label", "Images"], sorted(((k or "(none yet)"), v) for k, v in R["final_labels"].items()))
    if R["n_needs_team_decision"]:
        n = R["n_needs_team_decision"]
        L += ["", f"**{n} image{'s' if n != 1 else ''} had no majority.** Review {'them' if n != 1 else 'it'} together with "
              "`make adjudicate`, then run `make finalize` again."]
    L += ["", f"## 5. What this says about the images ({R['model']})", "",
          f"Images whose prompt asked for a direction: the light came from the requested side in "
          f"**{pct(d['share'])}** ({d['follows']} of {d['n']}). Final labels on these images: "
          f"{_mix_sentence(sd['directed_labels'])}.", "", "By split:", ""]
    L += _table(["Split", "What it is", "Images", "Follows the prompt", "Likely between"],
                [[f"`{s}`", BLOCKS.get(s.split("/")[-1], ("", ""))[1], b["n"], pct(b["share"]), f"{pct(b['range'][0])} - {pct(b['range'][1])}"]
                 for s, b in sd["by_split"].items()])
    L += ["", "By kind of sentence:", ""]
    L += _table(["The prompt names where...", "Images", "Follows the prompt", "Likely between"],
                [[{"light": "the light is", "shadow": "the shadow falls"}[k], b["n"], pct(b["share"]),
                  f"{pct(b['range'][0])} - {pct(b['range'][1])}"] for k, b in sd["by_kind"].items()])
    L += ["", f"- Sunny prompts that asked for **no** direction: {pct(sd['no_direction_clear_side'])} of "
          f"{sd['n_no_direction']} images still have a clear light side.",
          f"- Overcast prompts: {pct(sd['overcast_no_clear_side'])} of {sd['n_overcast']} images have no clear "
          "light side, as expected. If this is low, either SD3.5 ignores \"overcast\" or we read sides into soft shadows.",
          "", "Small groups (16 images) have wide ranges: treat per-split differences as hints, not results."]
    return "\n".join(L) + "\n"


def _fmt_value(v, is_kappa=False):
    if v is None:
        return "-"
    if isinstance(v, int) or is_kappa:
        return str(v)
    return pct(v)


def _decided_sentence(counts: dict) -> str:
    names = {"unanimous": "everyone agreed", "majority": "2 of 3 agreed", "majority_other": "2 of 3 saw no clear side",
             "team_decision": "decided together", "needs_team_decision": "still need a team decision",
             "unlabelled": "not labelled yet"}
    return "; ".join(f"{v} {names[k]}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])) + "."


def _mix_sentence(mix: dict) -> str:
    return ", ".join(f"{mix.get(k, 0)} {k}" for k in SIMPLE)