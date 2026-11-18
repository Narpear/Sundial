"""Score the SSIS rule against the human final labels. Pure Python.

1. Split the 200 labelled originals into two halves, stratified by prompt split and human answer
   (left / right / other), with a fixed seed. Hidden repeats are not in final_labels, so they are
   left out.
2. Tune the rule's thresholds (rule.Params) on the TUNE half: the grid point with the highest Cohen's
   kappa against the human labels. Ties go to the higher left/right accuracy, then the grid order.
3. Report on the TEST half only, with those thresholds fixed:
   - kappa, verifier (left/right/other) vs the human final label (left/right/other);
   - left/right accuracy: of the verifier's left/right calls, the share where humans gave the same
     side. A call on an image humans called "other" counts as WRONG (strict; the decision uses this).
     Also shown: the share among images both call left or right (lenient, as in the smoke test);
   - the "other" rate: how often the verifier says other, next to the human rate.
4. Checks on all 200 (thresholds fixed): left vs right bias, mirror consistency (SSIS is re-run on the
   mirrored image; a left/right call should flip), and the overcast control images.
5. Decision: proceed if kappa >= 0.6 and left/right accuracy >= 85% on the test half.
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import random
from pathlib import Path

from sundial.labeling.agreement import cohen_kappa, wilson_ci
from sundial.verifier.rule import LABELS, Params, classify

KAPPA_BAR = 0.6
ACC_BAR = 0.85
SWAP = {"left": "right", "right": "left", "other": "other"}

GRID = dict(
    conf_th=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    min_shadow_area=[0.0005, 0.001, 0.003],
    min_len=[0.01, 0.02, 0.04, 0.06],
    min_horiz=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6],
    min_agree=[0.0, 0.5],
    contact=["band", "centre"],
)
# Step-5 fallback, added after seeing the main result: the shape check rule.Params.min_rel_offset,
# swept on top of the tuned thresholds and reported next to them (never used for the decision).
SHAPE_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.5]


def three_way(label: str) -> str:
    return label if label in ("left", "right") else "other"


def load_pairs(path: Path) -> tuple[dict, dict]:
    orig, flip = {}, {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        (flip if r["flipped"] else orig)[r["image_id"]] = r
    return orig, flip


def load_final(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    for r in rows:
        r["human"] = three_way(r["final_label"])
    return rows


def split_halves(rows: list[dict], seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Stratified 50/50 split; the order within each stratum is a seeded hash, so it never changes."""
    strata = collections.defaultdict(list)
    for r in rows:
        strata[(r["split"], r["human"])].append(r)
    tune, test = [], []
    flip = 0  # alternate which half gets the odd one out, so the halves stay the same size
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda r: hashlib.sha256(f"{seed}:{r['label_id']}".encode()).hexdigest())
        for i, r in enumerate(items):
            (tune if (i + flip) % 2 == 0 else test).append(r)
        if len(items) % 2:
            flip ^= 1
    return tune, test


def grid(spec=GRID):
    keys = list(spec)
    for vals in itertools.product(*(spec[k] for k in keys)):
        yield Params(**dict(zip(keys, vals)))


def metrics(human: list[str], pred: list[str]) -> dict:
    n = len(human)
    calls = [(h, p) for h, p in zip(human, pred) if p != "other"]
    correct = sum(h == p for h, p in calls)
    both = [(h, p) for h, p in calls if h != "other"]
    human_lr = [(h, p) for h, p in zip(human, pred) if h != "other"]
    conf = {h: {p: 0 for p in LABELS} for h in LABELS}
    for h, p in zip(human, pred):
        conf[h][p] += 1
    return dict(
        n=n,
        kappa=cohen_kappa(human, pred),
        agreement=sum(h == p for h, p in zip(human, pred)) / n if n else float("nan"),
        n_calls=len(calls), n_correct=correct,
        lr_acc=correct / len(calls) if calls else float("nan"),
        lr_acc_ci=wilson_ci(correct, len(calls)) if calls else (float("nan"), float("nan")),
        n_both=len(both), lr_acc_both=sum(h == p for h, p in both) / len(both) if both else float("nan"),
        other_rate=pred.count("other") / n if n else float("nan"),
        human_other_rate=human.count("other") / n if n else float("nan"),
        coverage=sum(p != "other" for _, p in human_lr) / len(human_lr) if human_lr else float("nan"),
        confusion=conf,
    )


def bootstrap_kappa(human, pred, reps=2000, seed=0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(human)
    ks = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([human[i] for i in idx], [pred[i] for i in idx])
        if k == k:
            ks.append(k)
    ks.sort()
    return ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]


def tune(rows: list[dict], orig: dict, spec=GRID) -> tuple[Params, dict, list]:
    human = [r["human"] for r in rows]
    best, best_key, best_m, table = None, None, None, []
    for i, p in enumerate(grid(spec)):
        pred = [classify(orig[r["label_id"]], p)["label"] for r in rows]
        m = metrics(human, pred)
        key = (round(m["kappa"], 6), round(m["lr_acc"], 6) if m["lr_acc"] == m["lr_acc"] else -1, -i)
        table.append((p, m["kappa"], m["lr_acc"], m["other_rate"]))
        if best_key is None or key > best_key:
            best, best_key, best_m = p, key, m
    return best, best_m, table


def evaluate(final_path: Path, pairs_path: Path, seed: int = 0, spec=GRID, stability_seeds=range(1, 6)) -> dict:
    rows = load_final(final_path)
    orig, flip = load_pairs(pairs_path)
    missing = [r["label_id"] for r in rows if r["label_id"] not in orig]
    if missing:
        raise ValueError(f"{len(missing)} labelled images have no SSIS output, e.g. {missing[:3]}")
    tune_rows, test_rows = split_halves(rows, seed)
    best, tune_m, table = tune(tune_rows, orig, spec)

    def run(rs, p):
        return [classify(orig[r["label_id"]], p) for r in rs]

    test_res = run(test_rows, best)
    test_pred = [x["label"] for x in test_res]
    test_h = [r["human"] for r in test_rows]
    test_m = metrics(test_h, test_pred)
    test_m["kappa_ci"] = bootstrap_kappa(test_h, test_pred)
    default_m = metrics(test_h, [x["label"] for x in run(test_rows, Params())])

    # robustness: how much the test numbers move across the tune half's near-best settings
    table.sort(key=lambda t: -t[1])
    top = [t[0] for t in table[:10]]
    top_test = [metrics(test_h, [x["label"] for x in run(test_rows, p)]) for p in top]

    # all 200, thresholds fixed
    all_res = run(rows, best)
    preds = []
    for r, x in zip(rows, all_res):
        fx = classify(flip[r["label_id"]], best)["label"] if r["label_id"] in flip else None
        preds.append(dict(label_id=r["label_id"], half="tune" if r in tune_rows else "test", split=r["split"],
                          direction=r["direction"], human=r["human"], final_label=r["final_label"],
                          verifier=x["label"], reason=x["reason"], n_pairs=x["n_pairs"], n_used=x["n_used"],
                          light=x["light"], mirror=fx))
    all_m = metrics([p["human"] for p in preds], [p["verifier"] for p in preds])

    # left vs right bias
    side = {}
    for s in ("left", "right"):
        hs = [p for p in preds if p["human"] == s]
        vs = [p for p in preds if p["verifier"] == s]
        side[s] = dict(human_n=len(hs), recall=_share([p["verifier"] == s for p in hs]),
                       called_other=_share([p["verifier"] == "other" for p in hs]),
                       called_opposite=_share([p["verifier"] == SWAP[s] for p in hs]),
                       verifier_n=len(vs), precision=_share([p["human"] == s for p in vs]))
    test_side = {s: _share([p == s for h, p in zip(test_h, test_pred) if h == s]) for s in ("left", "right")}

    # mirror consistency
    lr = [p for p in preds if p["verifier"] != "other" and p["mirror"] is not None]
    mirror_m = dict(n=len(lr), flipped=sum(p["mirror"] == SWAP[p["verifier"]] for p in lr),
                    same=sum(p["mirror"] == p["verifier"] for p in lr),
                    lost=sum(p["mirror"] == "other" for p in lr),
                    other_to_lr=sum(1 for p in preds if p["verifier"] == "other" and p["mirror"] not in (None, "other")))
    mirror_m["rate"] = mirror_m["flipped"] / mirror_m["n"] if mirror_m["n"] else float("nan")

    oc = [p for p in preds if p["split"] == "control_overcast"]
    overcast = dict(n=len(oc), human=dict(collections.Counter(p["final_label"] for p in oc)),
                    verifier=dict(collections.Counter(p["verifier"] for p in oc)),
                    verifier_lr=sum(p["verifier"] != "other" for p in oc),
                    human_lr=sum(p["human"] != "other" for p in oc),
                    agree=sum(p["verifier"] == p["human"] for p in oc))

    by_split = {}
    for s in sorted({p["split"] for p in preds}):
        ps = [p for p in preds if p["split"] == s]
        m = metrics([p["human"] for p in ps], [p["verifier"] for p in ps])
        by_split[s] = dict(n=m["n"], agreement=m["agreement"], n_calls=m["n_calls"], lr_acc=m["lr_acc"],
                           other_rate=m["other_rate"], human_other_rate=m["human_other_rate"])

    reasons = dict(collections.Counter(p["reason"] for p in preds))
    errors = [p for p in preds if p["verifier"] != "other" and p["verifier"] != p["human"]]
    misses = [p for p in preds if p["verifier"] == "other" and p["human"] != "other"]

    # the same procedure on other random halves: is the held-out result a lucky or unlucky split?
    stability = []
    for s in stability_seeds:
        tu, te = split_halves(rows, s)
        p_s, tm, _ = tune(tu, orig, spec)
        m = metrics([r["human"] for r in te], [x["label"] for x in run(te, p_s)])
        stability.append(dict(seed=s, tune_kappa=tm["kappa"], kappa=m["kappa"], lr_acc=m["lr_acc"],
                              n_calls=m["n_calls"], lr_acc_both=m["lr_acc_both"], other_rate=m["other_rate"]))

    shape = []
    for r in SHAPE_SWEEP:
        p_r = Params(**dict(best.as_dict(), min_rel_offset=r))
        row = dict(min_rel_offset=r)
        for name, rs in (("tune", tune_rows), ("test", test_rows)):
            m = metrics([x["human"] for x in rs], [x["label"] for x in run(rs, p_r)])
            row[name] = dict(kappa=m["kappa"], lr_acc=m["lr_acc"], n_calls=m["n_calls"], coverage=m["coverage"])
        shape.append(row)

    passed_k = test_m["kappa"] >= KAPPA_BAR
    passed_a = test_m["lr_acc"] >= ACC_BAR
    return dict(
        seed=seed, n=len(rows), n_tune=len(tune_rows), n_test=len(test_rows),
        params=best.as_dict(), grid_size=len(table), tune=tune_m, test=test_m, test_default=default_m,
        test_near_best=dict(kappa=[m["kappa"] for m in top_test], lr_acc=[m["lr_acc"] for m in top_test]),
        all=all_m, side=side, test_side_recall=test_side, mirror=mirror_m, overcast=overcast,
        by_split=by_split, reasons=reasons, stability=stability, shape_sweep=shape,
        n_wrong_side=sum(p["human"] in ("left", "right") for p in errors),
        n_call_on_other=sum(p["human"] == "other" for p in errors), n_missed=len(misses),
        decision=dict(kappa_ok=passed_k, acc_ok=passed_a, proceed=passed_k and passed_a),
        predictions=preds,
    )


def _share(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else float("nan")


# ---------------------------------------------------------------- report

def pct(x):
    return "n/a" if x != x else f"{100 * x:.0f}%"


def ci(lo_hi):
    lo, hi = lo_hi
    return f"{100 * lo:.0f}-{100 * hi:.0f}%"


def _conf_table(c):
    lines = ["| human \\ verifier | left | right | other |", "| --- | --- | --- | --- |"]
    for h in LABELS:
        lines.append(f"| {h} | " + " | ".join(str(c[h][p]) for p in LABELS) + " |")
    return "\n".join(lines)


def render(R: dict, set_name: str) -> str:
    t, d, p = R["test"], R["test_default"], R["params"]
    verdict = "PROCEED" if R["decision"]["proceed"] else "DOES NOT PASS"
    nb = R["test_near_best"]
    out = [
        f"# SSIS verifier vs human labels (`{set_name}`)",
        "",
        "## Summary",
        "",
        f"- **Decision: {verdict}.** Bar: kappa >= {KAPPA_BAR} and left/right calls >= {ACC_BAR:.0%} correct, on the held-out half.",
        f"- **Kappa {t['kappa']:.2f}** (bootstrap 95%: {t['kappa_ci'][0]:.2f} to {t['kappa_ci'][1]:.2f}) "
        f"-> {'pass' if R['decision']['kappa_ok'] else 'FAIL'}. For comparison, two of us agree at kappa 0.75-0.79.",
        f"- **Left/right calls correct: {pct(t['lr_acc'])}** ({t['n_correct']} of {t['n_calls']}; likely {ci(t['lr_acc_ci'])}) "
        f"-> {'pass' if R['decision']['acc_ok'] else 'FAIL'}. A call on an image we labelled other counts as wrong; "
        f"among images both call left or right it is {pct(t['lr_acc_both'])} ({t['n_both']}).",
        f"- **Says other on {pct(t['other_rate'])}** of held-out images (we said other on {pct(t['human_other_rate'])}); "
        f"it gives a side on {pct(t['coverage'])} of the images we gave a side.",
        f"- Tuned on {R['n_tune']} images, tested on {R['n_test']} others ({R['grid_size']} threshold settings tried).",
        "",
        "## 1. Held-out half",
        "",
        "| | Tuned thresholds | Smoke-test defaults (untuned) |",
        "| --- | --- | --- |",
        f"| Kappa | **{t['kappa']:.2f}** | {d['kappa']:.2f} |",
        f"| Left/right calls correct (strict) | **{pct(t['lr_acc'])}** ({t['n_correct']}/{t['n_calls']}) | {pct(d['lr_acc'])} ({d['n_correct']}/{d['n_calls']}) |",
        f"| ... among images both call left/right | {pct(t['lr_acc_both'])} ({t['n_both']}) | {pct(d['lr_acc_both'])} ({d['n_both']}) |",
        f"| Says other | {pct(t['other_rate'])} | {pct(d['other_rate'])} |",
        f"| Gives a side when we did | {pct(t['coverage'])} | {pct(d['coverage'])} |",
        "",
        f"Tune half with the chosen thresholds: kappa {R['tune']['kappa']:.2f}, left/right {pct(R['tune']['lr_acc'])}. "
        f"The 10 best settings on the tune half give, on the test half, kappa {min(nb['kappa']):.2f}-{max(nb['kappa']):.2f} "
        f"and left/right {pct(min(nb['lr_acc']))}-{pct(max(nb['lr_acc']))}: how much the result depends on the exact choice.",
        "",
        "Held-out confusion (rows: our final label, columns: verifier):",
        "",
        _conf_table(t["confusion"]),
        "",
        "**Chosen thresholds:** " + ", ".join(f"`{k}={v}`" for k, v in p.items()),
        "",
        "**Other random halves** (same tuning, different split seed; the decision uses seed 0 only):",
        "",
        "| Split seed | Tune kappa | Test kappa | Left/right correct (strict) | ... both left/right | Says other |",
        "| --- | --- | --- | --- | --- | --- |",
        *[f"| {x['seed']} | {x['tune_kappa']:.2f} | {x['kappa']:.2f} | {pct(x['lr_acc'])} ({x['n_calls']} calls) "
          f"| {pct(x['lr_acc_both'])} | {pct(x['other_rate'])} |" for x in R["stability"]],
        "",
        "## 2. Left vs right bias (all 200, thresholds fixed)",
        "",
        "The images lean left (more left than right in our labels), so a rule that leans left would look better than it is.",
        "",
        "| Side | We said | Verifier finds it | ... says other | ... says the opposite | Verifier said | Of those, we agree |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in ("left", "right"):
        x = R["side"][s]
        out.append(f"| {s} | {x['human_n']} | {pct(x['recall'])} | {pct(x['called_other'])} | {pct(x['called_opposite'])} "
                   f"| {x['verifier_n']} | {pct(x['precision'])} |")
    m = R["mirror"]
    oc = R["overcast"]
    out += [
        "",
        f"Held-out half only: finds left {pct(R['test_side_recall']['left'])}, right {pct(R['test_side_recall']['right'])}.",
        "",
        f"**Mirror test** (SSIS re-run on each image flipped left-right): of {m['n']} left/right calls, "
        f"{m['flipped']} flip side ({pct(m['rate'])}), {m['same']} keep the same side, {m['lost']} become other. "
        f"{m['other_to_lr']} images called other become left/right when mirrored.",
        "",
        "## 3. Overcast control images",
        "",
        f"{oc['n']} prompts ask for overcast, soft light (no clear shadow expected). "
        f"We gave a side on {oc['human_lr']}; the verifier gave a side on {oc['verifier_lr']}; it matches our 3-way label on {oc['agree']}.",
        "",
        f"- Our labels: {_fmt_counter(oc['human'])}",
        f"- Verifier: {_fmt_counter(oc['verifier'])}",
        "",
        "## 4. By prompt split (all 200, partly the tune half)",
        "",
        "| Split | Images | Same 3-way answer | Verifier left/right calls | Correct | Verifier other | Our other |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s, x in R["by_split"].items():
        out.append(f"| {s} | {x['n']} | {pct(x['agreement'])} | {x['n_calls']} | {pct(x['lr_acc'])} "
                   f"| {pct(x['other_rate'])} | {pct(x['human_other_rate'])} |")
    a = R["all"]
    out += [
        "",
        "## 5. Where it goes wrong (all 200)",
        "",
        f"All 200: kappa {a['kappa']:.2f}, left/right calls {pct(a['lr_acc'])} correct ({a['n_correct']}/{a['n_calls']}).",
        "",
        f"- **Wrong side**: {R['n_wrong_side']} images where we saw one side and the verifier the other.",
        f"- **Side where we saw none**: {R['n_call_on_other']} images we labelled other (none / unclear / conflict) but the verifier gave a side.",
        f"- **Missed**: {R['n_missed']} images where we gave a side and the verifier said other.",
        f"- Why it said other / what it used: {_fmt_counter(R['reasons'])}",
        "",
        "## 6. Fallback tried: a shape check against soft blobs",
        "",
        "Most misfires are a side read from a soft dark blob under the object (overcast, lamp-lit) or from one of",
        "several disagreeing shadows (images we called conflict / unclear). The check drops a pair unless the shadow",
        "sticks out sideways by at least `min_rel_offset` x the object's width. Thresholds otherwise as above.",
        "",
        "| min_rel_offset | Tune kappa | Tune left/right | Test kappa | Test left/right | Test: gives a side when we did |",
        "| --- | --- | --- | --- | --- | --- |",
        *[f"| {x['min_rel_offset']} | {x['tune']['kappa']:.2f} | {pct(x['tune']['lr_acc'])} ({x['tune']['n_calls']}) "
          f"| {x['test']['kappa']:.2f} | {pct(x['test']['lr_acc'])} ({x['test']['n_calls']}) | {pct(x['test']['coverage'])} |"
          for x in R["shape_sweep"]],
        "",
        "Per-image results: `predictions.jsonl` (label ids only; `data/labelsets/<set>/key.json` has the prompts).",
    ]
    return "\n".join(out) + "\n"


def _fmt_counter(c):
    return ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])) or "none"


def write(R: dict, out_dir: Path, set_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "w") as f:
        for p in R["predictions"]:
            f.write(json.dumps(p) + "\n")
    summary = {k: v for k, v in R.items() if k != "predictions"}
    (out_dir / "report.json").write_text(json.dumps(summary, indent=1, default=list))
    (out_dir / "report.md").write_text(render(R, set_name))
