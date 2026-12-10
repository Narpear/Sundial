"""Tables and significance tests for the evaluation bundle: every metric, every subset of the test set.

    python scripts/evaluation/eval_tables.py --config scripts/evaluation/final_eval.json

Writes to <out>/tables/ (Markdown for reading, CSV for analysis, LaTeX for the paper):
  main.*                  one row per model, the headline numbers (overall test set, both judges + PickScore)
  by_subset_<metric>.*    one table per metric: rows = models, columns = Overall, ID, OOD, ID-OOD gap, each block,
                          light / shadow wording, one / two objects
  significance.csv        every comparison in the config x every metric x every subset: difference, 95% CI,
                          sign-flip p, Holm-adjusted p (per metric and subset), prompts better / worse
  significance.md         the same for Overall, ID and OOD, readable
  per_prompt.csv          one row per test prompt: block, direction, and per model every measure averaged over the
                          prompt's seeds -- for your own paired tests
  nodir.*                 prompts without a direction: shadow found (SSIS, VLM), sideways lean, PickScore
VLM columns appear once scripts/evaluation/vlm_judge_bundle.py has scored the models (vlm.jsonl).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.evaluation import bundle as B  # noqa: E402

# metric id, label, kind ("pct" = share of images, "num" = mean value), higher is better?
METRICS = [
    ("ssis_correct", "Correct side (SSIS)", "pct", True),
    ("ssis_wrong", "Wrong side (SSIS)", "pct", False),
    ("ssis_sideways", "Clear side at all (SSIS)", "pct", True),
    ("ssis_found", "Shadow found (SSIS)", "pct", True),
    ("ssis_shift", "Shift toward the correct side (SSIS, object widths)", "num", True),
    ("vlm_correct", "Correct side (VLM)", "pct", True),
    ("vlm_wrong", "Wrong side (VLM)", "pct", False),
    ("vlm_score", "VLM light score toward the requested side", "num", True),
    ("pickscore", "PickScore", "num", True),
]
TEST_METRICS = ("ssis_shift", "ssis_correct", "ssis_wrong", "vlm_score", "vlm_correct", "vlm_wrong", "pickscore")


def fmt(v, kind):
    if v is None:
        return "-"
    return f"{100 * v:.1f}" if kind == "pct" else f"{v:+.3f}" if kind == "num" and abs(v) < 5 else f"{v:.2f}"


def write_table(base: Path, header: list[str], rows: list[list[str]], caption: str):
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
    base.with_suffix(".md").write_text(f"{caption}\n\n" + "\n".join(md) + "\n")
    with base.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")  # noqa: E731
    tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
           r"\toprule", " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{esc(caption)}}}", r"\end{table}"]
    base.with_suffix(".tex").write_text("\n".join(tex) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("scripts/evaluation/final_eval.json"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--reps", type=int, default=20000)
    a = ap.parse_args()
    cfg = B.load_config(a.config)
    models = B.load_models(cfg, a.split)
    by_id = {m.id: m for m in models}
    meta = B.load_meta(a.split)
    keys = set().union(*(m.d.keys() for m in models))
    subs = B.subsets(meta, keys)
    out = cfg["out"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    metrics = [m for m in METRICS if any(x.has(m[0]) for x in models)]
    n_img = len(models[0].d)

    # ---- main table
    header = ["Model", "Correct (SSIS) %", "Wrong (SSIS) %", "Correct among sideways %", "Shadow found %"]
    has_vlm = any(x.has("vlm_correct") for x in models)
    if has_vlm:
        header += ["Correct (VLM) %", "Wrong (VLM) %"]
    header += ["PickScore", "No direction: shadow found %"]
    rows = []
    for m in models:
        S = subs["Overall"]
        c, s = B.rate(m, "ssis_correct", S), B.rate(m, "ssis_sideways", S)
        r = [m.label, fmt(c, "pct"), fmt(B.rate(m, "ssis_wrong", S), "pct"),
             fmt(c / s if s else None, "pct"), fmt(B.rate(m, "ssis_found", S), "pct")]
        if has_vlm:
            r += [fmt(B.rate(m, "vlm_correct", S) if m.has("vlm_correct") else None, "pct"),
                  fmt(B.rate(m, "vlm_wrong", S) if m.has("vlm_wrong") else None, "pct")]
        pv = [v["pickscore"] for v in list(m.m.values()) + list(m.nm.values()) if v.get("pickscore") is not None]
        ps = sum(pv) / len(pv) if pv else None          # all images, with and without a direction
        r += [f"{ps:.2f}" if ps is not None else "-",
              fmt(B.rate(m, "ssis_found", set(m.nd), nodir=True) if m.nd else None, "pct")]
        rows.append(r)
    write_table(out / "main", header, rows,
                f"Test set: {n_img} images with a direction per model ({len(subs['Overall']) // 2} prompts x 2 "
                "seeds), same prompts and seeds for every model. SSIS: shadow at least 0.3 object widths to a "
                "side. VLM: Qwen2.5-VL-7B, 4 questions averaged.")

    # ---- one table per metric, all subsets
    cols = list(subs)
    for mid, label, kind, _ in metrics:
        header = ["Model"] + cols[:3] + ["ID-OOD gap"] + cols[3:]
        rows = []
        for m in models:
            if not m.has(mid):
                continue
            vals = {s: B.rate(m, mid, subs[s]) for s in cols}
            gap = None if vals.get("ID") is None or vals.get("OOD") is None else vals["ID"] - vals["OOD"]
            rows.append([m.label] + [fmt(vals[s], kind) for s in cols[:3]] + [fmt(gap, kind)]
                        + [fmt(vals[s], kind) for s in cols[3:]])
        unit = "% of images" if kind == "pct" else "mean per image"
        write_table(out / f"by_subset_{mid}", header, rows, f"{label} ({unit}) on each subset of the test set.")

    # ---- significance
    pairs = [(by_id[x], by_id[y]) for x, y in cfg.get("comparisons", []) if x in by_id and y in by_id]
    results = []
    for mid in TEST_METRICS:
        for sname, S in subs.items():
            fam = []
            for a_, b_ in pairs:
                if not (a_.has(mid) and b_.has(mid)):
                    continue
                r = B.paired(a_, b_, mid, S, a.reps)
                if r:
                    fam.append({"metric": mid, "subset": sname, "a": a_.label, "b": b_.label, **r})
            for r, ph in zip(fam, B.holm([r["p"] for r in fam])):
                r["p_holm"] = ph
            results += fam
    fields = ["metric", "subset", "b", "a", "diff", "lo", "hi", "p", "p_holm", "prompts", "better", "worse"]
    with (out / "significance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    L = ["# Paired comparisons", "",
         "B minus A over prompts (each prompt's seeds averaged). p: two-sided sign-flip test; Holm: adjusted over "
         "all comparisons of the same metric and subset. Rates are per prompt (share of its images).", ""]
    labels = {m[0]: m[1] for m in METRICS}
    for mid in TEST_METRICS:
        rs = [r for r in results if r["metric"] == mid and r["subset"] in ("Overall", "ID", "OOD")]
        if not rs:
            continue
        L += [f"## {labels[mid]}", "", "| Subset | B vs A | Difference [95% CI] | p | Holm p | Prompts better / worse |",
              "|---|---|---|---|---|---|"]
        for r in rs:
            L.append(f"| {r['subset']} | {r['b']} vs {r['a']} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                     f"{B.fmt_p(r['p'])} | {B.fmt_p(r['p_holm'])} | {r['better']} / {r['worse']} |")
        L.append("")
    (out / "significance.md").write_text("\n".join(L))

    # ---- per-prompt export
    pids = sorted({B.prompt_of(k) for k in subs["Overall"]})
    cols_pp = [(m, mid) for m in models for mid, *_ in METRICS if m.has(mid)]
    pp = {(m.id, mid): B.per_prompt(m, mid, subs["Overall"]) for m, mid in cols_pp}
    with (out / "per_prompt.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "block", "direction", "phrasing", "n_objects", "prompt"]
                   + [f"{m.id}:{mid}" for m, mid in cols_pp])
        for pid in pids:
            mt = meta.get(pid, {})
            w.writerow([pid, mt.get("block"), mt.get("direction"), mt.get("phrasing"), mt.get("n_objects"),
                        mt.get("prompt")] + [pp[(m.id, mid)].get(pid, "") for m, mid in cols_pp])

    # ---- prompts without a direction
    nmodels = [m for m in models if m.nd]
    if nmodels:
        nkeys = set().union(*(m.nd.keys() for m in nmodels))
        nsubs = B.nodir_subsets(meta, nkeys)
        header = ["Model"] + [f"Shadow found (SSIS) %, {s}" for s in nsubs]
        if any("vlm_found" in v for m in nmodels for v in m.nm.values()):
            header += ["Shadow found (VLM) %"]
        header += ["Leans left / right", "PickScore"]
        rows = []
        for m in nmodels:
            r = [m.label] + [fmt(B.rate(m, "ssis_found", nsubs[s], nodir=True), "pct") for s in nsubs]
            if "Shadow found (VLM) %" in header:
                r.append(fmt(B.rate(m, "vlm_found", nsubs["Overall"], nodir=True), "pct"))
            S = nsubs["Overall"]
            ps = B.rate(m, "pickscore", S, nodir=True)
            r += [f"{sum(m.nm[k]['lean_left'] for k in S if k in m.nm):.0f} / "
                  f"{sum(m.nm[k]['lean_right'] for k in S if k in m.nm):.0f}", f"{ps:.2f}" if ps else "-"]
            rows.append(r)
        write_table(out / "nodir", header, rows,
                    "Prompts without a direction (192 prompts x 2 seeds): is there a shadow, and does it lean?")
    print(f"tables -> {out}")
    print((out / "main.md").read_text())


if __name__ == "__main__":
    main()
