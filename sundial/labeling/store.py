"""Where labels live: one append-only log file per labeler, data/labels/<set>/<labeler>.jsonl.

WHY AN APPEND-ONLY LOG
Every click is one line, written and flushed to disk before the app moves on, so closing the
browser or a crash loses at most the click in flight. Nothing is ever overwritten: an undo is
recorded as its own event, and re-labelling an image is a new label event. To get a labeler's
current labels we replay the log from the top (`replay`). This also leaves a full record of
what each person did, which is useful if a result looks odd later.

Events:
    {"type": "label", "image_id": ..., "label": ..., "ts": ..., "sec": seconds on the image}
    {"type": "undo", "ts": ...}         cancels the most recent label event still in effect

If a line is cut off (e.g. the machine died mid-write), it is skipped and reported, not fatal.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from sundial.labeling import LABELS

_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
ADJUDICATION = "adjudication"  # reserved log name for team decisions on disputed images


def validate_labeler(name: str) -> str:
    if not _NAME.match(name or "") or name == ADJUDICATION:
        raise ValueError(f"labeler name {name!r} must be lowercase letters/digits/_/- (start with a letter), "
                         f"at most 32 characters, and not {ADJUDICATION!r}")
    return name


def read_events(path: Path) -> tuple[list[dict], int]:
    """Returns (events, number of unreadable lines)."""
    path = Path(path)
    if not path.exists():
        return [], 0
    events, bad = [], 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return events, bad


def replay(events: list[dict]) -> dict[str, dict]:
    """Current labels after applying every event in order: {image_id: label event}.

    Undo removes the most recent label event still in effect; if that event had re-labelled an
    image, the image's earlier label comes back."""
    active: list[dict] = []
    for e in events:
        if e.get("type") == "label":
            active.append(e)
        elif e.get("type") == "undo" and active:
            active.pop()
    current: dict[str, dict] = {}
    for e in active:
        current[e["image_id"]] = e  # later labels of the same image win
    return current


class LabelLog:
    """One labeler's log. Thread-safe appends; each append is flushed and fsynced."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _append(self, event: dict) -> None:
        line = json.dumps(event, sort_keys=True) + "\n"
        with self._lock:
            # If a crash left a half-written last line, end it first; otherwise this event would be
            # glued onto the broken line and lost with it.
            if self.path.exists() and self.path.stat().st_size > 0:
                with self.path.open("rb") as f:
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        line = "\n" + line
            with self.path.open("a") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())

    def label(self, image_id: str, label: str, sec: float | None = None) -> dict:
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r}; allowed: {LABELS}")
        e = {"type": "label", "image_id": image_id, "label": label,
             "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "sec": None if sec is None else round(float(sec), 2)}
        self._append(e)
        return e

    def undo(self) -> None:
        self._append({"type": "undo", "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def current(self) -> dict[str, dict]:
        return replay(read_events(self.path)[0])

    def last_label(self) -> dict | None:
        events = read_events(self.path)[0]
        active = []
        for e in events:
            if e.get("type") == "label":
                active.append(e)
            elif e.get("type") == "undo" and active:
                active.pop()
        return active[-1] if active else None


def load_all(labels_dir: Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, dict]], dict[str, int]]:
    """Every labeler's current labels in a set folder.

    Returns (labels, events_by_labeler, unreadable_lines): labels[labeler][image_id] = label.
    The adjudication log is not included; see `load_adjudication`."""
    labels, full, bad = {}, {}, {}
    d = Path(labels_dir)
    if not d.exists():
        return labels, full, bad
    for p in sorted(d.glob("*.jsonl")):
        if p.stem == ADJUDICATION:
            continue
        events, nbad = read_events(p)
        cur = replay(events)
        labels[p.stem] = {i: e["label"] for i, e in cur.items()}
        full[p.stem] = cur
        bad[p.stem] = nbad
    return labels, full, bad


def load_adjudication(labels_dir: Path) -> dict[str, str]:
    events, _ = read_events(Path(labels_dir) / f"{ADJUDICATION}.jsonl")
    return {i: e["label"] for i, e in replay(events).items()}
