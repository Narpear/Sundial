"""Human labeling of generated images: build a blind label set, label it, and finalize the labels.

Folders (relative to the repo root):
    data/labelsets/<set>/   images/ (shared as a zip), key.json, set.json, report.md   <- labelset.py
    data/labels/<set>/      <your name>.jsonl, adjudication.jsonl                      <- server.py
    data/final/<set>/       final_labels.jsonl, report.md, to_adjudicate.json          <- finalize.py

No script ever deletes anything in data/labels/. Everything else is rebuilt when its script runs.
"""

LABELS = ("left", "right", "none", "unclear", "conflict")

LABEL_HELP = {
    "left": "Light comes from the left: cast shadows fall toward the right, on whatever surface is there.",
    "right": "Light comes from the right: cast shadows fall toward the left, on whatever surface is there.",
    "none": "No readable cast shadow: no shadow at all, only a soft dark blob right under the object (overcast "
            "look), or no surface for a shadow to fall on. Also when only the shading on the object shows a side.",
    "unclear": "There is a cast shadow, but it points mostly toward or away from the camera, or you cannot tell the side.",
    "conflict": "Shadows point to different sides (e.g. two objects whose shadows disagree).",
}


def simple(label: str) -> str:
    """The three-way version used for agreement and accuracy: left, right, or other."""
    return label if label in ("left", "right") else "other"