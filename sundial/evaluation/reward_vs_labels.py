"""Does the direction reward agree with our labels? Standard library only.

Compares the measured light side (sundial/reward/direction.py) with each person's label, without
turning the measurement into left / right / other. Our three votes per image become a score from
-1 to +1: +1/3 for each person who saw light from the right, -1/3 for each who saw it from the left,
0 for none / unclear / conflict.

THE CHECKS (bars fixed before looking at the continuous results)
1. Clear images: on images all labellers called left (or all right), the measurement points the
   same way. An image where SSIS finds no shadow counts as a miss. PASS at 90% or more.
2. Spectrum: across all images, a higher vote score goes with a higher measured score (Spearman rank
   correlation). PASS at 0.6 or more.
Also reported, without a bar: whether SSIS finds a shadow when we saw a side, the mirror test (the
score should flip sign when the image is flipped left-right), and the average R_dir by final label.

No setting is tuned on these labels, so all images count as test images.
Every run overwrites its own three output files (OUTPUT_FILES) and touches nothing else.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from sundial.reward.direction import MIN_SCORE, light_score, measured_offset, r_dir, shadow_offset

SIGN_BAR, SPEARMAN_BAR = 0.9, 0.6
OUTPUT_FILES = ("direction_reward_report.md", "direction_reward_report.json", "direction_reward_per_image.jsonl")
_VOTE = {"right": 1, "left": -1}


def vote_score(labels: list[str]) -> float:
    return sum(_VOTE.get(x, 0) for x in labels) / len(labels) if labels else 0.0


def ranks(xs: list[float]) -> list[float]:
    """Ranks starting at 0; tied values share their average rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2:
        return None
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def spearman(a: list[float], b: list[float]) -> float | None:
    return pearson(ranks(a), ranks(b))


def load_pairs(path: Path) -> dict[tuple[str, bool], list[dict]]:
    """{(image_id, flipped): pairs} from the saved SSIS output (one JSON line per image)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["image_id"], bool(r.get("flipped", False)))] = r["pairs"]
    return out


def load_widths(path: Path) -> dict[str, int]:
    """{image_id: width in pixels} of the mirrored images (needed to map mirrored pairs back)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("flipped") and r.get("hw"):
                out[r["image_id"]] = r["hw"][1]
    return out


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def evaluate(pairs_path: Path, final_labels_path: Path, min_score: float = MIN_SCORE,
             mirror_retry: bool = True) -> dict:
    pairs = load_pairs(pairs_path)
    widths = load_widths(pairs_path)
    finals = [json.loads(l) for l in Path(final_labels_path).read_text().splitlines() if l.strip()]
    missing = [r["label_id"] for r in finals if (r["source_image_id"], False) not in pairs]
    if missing:
        raise ValueError(f"{len(missing)} labelled images have no SSIS output, e.g. {missing[:3]}")

    rows = []
    for r in finals:
        votes = list(r["labels"].values())
        original = pairs[(r["source_image_id"], False)]
        flipped = pairs.get((r["source_image_id"], True))
        width = widths.get(r["source_image_id"])
        use_mirror = mirror_retry and flipped is not None and width is not None
        off = measured_offset(original, flipped if use_mirror else None, width, min_score)
        from_mirror = off is not None and shadow_offset(original, min_score) is None
        rows.append({"id": r["label_id"], "split": r["split"], "direction": r["direction"],
                     "expects_shadow": r["expects_shadow"], "final": r["final_label"],
                     "n_saw_side": sum(v in _VOTE for v in votes), "n_voters": len(votes),
                     "vote": vote_score(votes), "offset": off, "light": light_score(off),
                     "from_mirror": from_mirror, "offset_original": shadow_offset(original, min_score),
                     "offset_mirror": None if flipped is None else shadow_offset(flipped, min_score)})

    # 1. clear images
    clear = [r for r in rows if r["n_voters"] and abs(r["vote"]) == 1]
    same = sum(1 for r in clear if r["offset"] is not None and r["light"] * r["vote"] > 0)
    no_shadow = sum(1 for r in clear if r["offset"] is None)
    found = len(clear) - no_shadow
    # 2. spectrum
    rho = spearman([r["light"] for r in rows], [r["vote"] for r in rows])

    checks = [
        {"check": "Clear images: points the same way as all labellers", "value": same / len(clear) if clear else None,
         "detail": f"{same} of {len(clear)}; SSIS found no shadow in {no_shadow}; "
                   f"of the {found} where it found one, {same} point the same way",
         "rule": f"PASS at {SIGN_BAR:.0%} or more"},
        {"check": "Spectrum: rank correlation with our vote score", "value": rho, "detail": f"{len(rows)} images",
         "rule": f"PASS at {SPEARMAN_BAR} or more"},
    ]
    passes = [checks[0]["value"] is not None and checks[0]["value"] >= SIGN_BAR,
              rho is not None and rho >= SPEARMAN_BAR]
    for c, ok in zip(checks, passes):
        c["status"] = "PASS" if ok else "FAIL"

    # extras
    by_n = {n: {"n": len(g), "mean_size": _mean(abs(r["light"]) for r in g)}
            for n in sorted({r["n_saw_side"] for r in rows}) for g in [[r for r in rows if r["n_saw_side"] == n]]}
    saw = [r for r in rows if r["final"] in _VOTE]
    no_side = [r for r in rows if r["final"] not in _VOTE]
    detection = {"we_saw_side": len(saw), "shadow_found_when_we_saw_side": sum(r["offset"] is not None for r in saw),
                 "we_saw_no_side": len(no_side),
                 "no_shadow_found_when_we_saw_none": sum(r["offset"] is None for r in no_side)}
    # two independent passes: the original image's own offset, not the one the retry may have filled in
    mirrored = [r for r in rows if r["offset_original"] is not None and r["offset_mirror"] is not None]
    mirror = {"n": len(mirrored), "flips": sum(r["offset_original"] * r["offset_mirror"] < 0 for r in mirrored),
              "correlation": pearson([r["offset_original"] for r in mirrored], [-r["offset_mirror"] for r in mirrored])}
    directed = [r for r in rows if r["direction"] in _VOTE and r["offset"] is not None]
    by_final = {}
    for name, test in (("follows the prompt", lambda r: r["final"] == r["direction"]),
                       ("opposite side", lambda r: r["final"] in _VOTE and r["final"] != r["direction"]),
                       ("no clear side", lambda r: r["final"] not in _VOTE)):
        g = [r_dir(r["offset"], r["direction"]) for r in directed if test(r)]
        by_final[name] = {"n": len(g), "mean_r_dir": _mean(g)}

    return {"n_images": len(rows), "n_directed": sum(r["direction"] in _VOTE for r in rows), "min_score": min_score,
            "mirror_retry": mirror_retry, "from_mirror": sum(r["from_mirror"] for r in rows), "checks": checks,
            "passed": all(passes), "size_by_n_saw_side": by_n, "detection": detection,
            "mirror": mirror, "r_dir_by_final_label": by_final, "rows": rows}


def _f(x, pct=False):
    if x is None:
        return "-"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def render(R: dict) -> str:
    c1, c2 = R["checks"]
    det, mir = R["detection"], R["mirror"]
    L = ["# Direction reward vs our labels", "",
         "## Summary", "",
         f"- **Decision: {'PASSES' if R['passed'] else 'DOES NOT PASS'}** both checks "
         f"({sum(c['status'] == 'PASS' for c in R['checks'])} of 2 pass).",
         f"- {R['n_images']} labelled images ({R['n_directed']} prompts ask for a direction, {R['n_images'] - R['n_directed']} do not). The cutoff 0.3 was chosen on these labels, so this is a validation result, not a test result. "
         f"SSIS confidence cutoff: {R['min_score']}. Mirror retry: "
         + (f"on (used for {R['from_mirror']} images)." if R["mirror_retry"] else "off."), "",
         "## How to read this", "",
         "- **Measured score**: where the shadows say the light comes from, from -1 (clearly left) through 0 "
         "(no side) to +1 (clearly right). See `sundial/reward/direction.py`.",
         "- **Our vote score**: the same scale from our three labels: +1/3 for each person who saw light from the "
         "right, -1/3 for each who saw it from the left, 0 for none / unclear / conflict.",
         "- **Rank correlation (Spearman)**: 1 = the two scores put the images in exactly the same order, 0 = unrelated.", "",
         "## 1. Checks", "",
         "| Check | Result | Details | Rule | Status |", "| --- | --- | --- | --- | --- |",
         f"| {c1['check']} | {_f(c1['value'], True)} | {c1['detail']} | {c1['rule']} | **{c1['status']}** |",
         f"| {c2['check']} | {_f(c2['value'])} | {c2['detail']} | {c2['rule']} | **{c2['status']}** |", "",
         "## 2. Does the measurement grow with how clearly we saw a side?", "",
         "| People who saw a side | Images | Average size of the measured score |", "| --- | --- | --- |"]
    for n, v in R["size_by_n_saw_side"].items():
        L.append(f"| {n} | {v['n']} | {_f(v['mean_size'])} |")
    L += ["", "## 3. Does SSIS find a shadow?", "",
          f"- When we saw a side (final label left or right): SSIS found a shadow in "
          f"{det['shadow_found_when_we_saw_side']} of {det['we_saw_side']}. The rest get the no-shadow reward (-1) "
          "even though they may be correct.",
          f"- When we saw no side: SSIS found no shadow in {det['no_shadow_found_when_we_saw_none']} of "
          f"{det['we_saw_no_side']}; in the others it usually measures a shadow near 0 (a blob under the object).", "",
          "## 4. Mirror test", ""]
    if mir["n"]:
        L.append(f"On the left-right flipped images, the measured offset changes sign in {mir['flips']} of {mir['n']} "
                 f"images (correlation with the original, sign reversed: {_f(mir['correlation'])}). "
                 "This shows the measurement reads the image rather than defaulting to a side.")
    else:
        L.append("No flipped images in the SSIS output.")
    L += ["", "## 5. Average R_dir by our final label (prompts that ask for a direction)", "",
          "| Our final label | Images | Average R_dir |", "| --- | --- | --- |"]
    for name, v in R["r_dir_by_final_label"].items():
        L.append(f"| {name} | {v['n']} | {_f(v['mean_r_dir'])} |")
    L += ["", "R_dir should be clearly positive for 'follows the prompt', negative for 'opposite side' and near 0 "
          "for 'no clear side'. Images with no shadow found are not in this table: they get -1.", ""]
    return "\n".join(L)


def write(R: dict, out_dir: Path) -> list[Path]:
    """Writes (overwrites) only the files in OUTPUT_FILES. Never deletes anything else in out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js, per = (out_dir / n for n in OUTPUT_FILES)
    with per.open("w") as f:
        for r in R["rows"]:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    js.write_text(json.dumps({k: v for k, v in R.items() if k != "rows"}, indent=2))
    md.write_text(render(R))
    return [md, js, per]