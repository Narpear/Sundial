"""store.py: label logs. The rules being tested: every click is on disk, nothing is overwritten,
undo and re-labelling replay correctly, and a damaged line cannot destroy a session."""
import pytest

from sundial.labeling.store import (LabelLog, load_adjudication, load_all, read_events, replay,
                                    validate_labeler)


@pytest.mark.parametrize("name", ["adithya", "a", "prerana_2", "team-a"])
def test_valid_names(name):
    assert validate_labeler(name) == name


@pytest.mark.parametrize("name", ["", "Adithya", "2bad", "has space", "a" * 40, "adjudication", "../x"])
def test_invalid_names(name):
    with pytest.raises(ValueError):
        validate_labeler(name)


def L(i, lab):
    return {"type": "label", "image_id": i, "label": lab}


U = {"type": "undo"}


def test_replay_basic_relabel_and_undo():
    assert {i: e["label"] for i, e in replay([L("a", "left"), L("b", "right")]).items()} == {"a": "left", "b": "right"}
    assert replay([L("a", "left"), L("a", "none")])["a"]["label"] == "none"  # later label wins
    assert replay([L("a", "left"), U]) == {}
    # undoing a re-label brings the earlier label back
    assert replay([L("a", "left"), L("a", "none"), U])["a"]["label"] == "left"
    assert replay([U, U, L("a", "left")])["a"]["label"] == "left"  # extra undos are harmless
    assert replay([L("a", "left"), L("b", "right"), U, U]) == {}


def test_log_writes_every_event_to_disk(tmp_path):
    log = LabelLog(tmp_path / "x.jsonl")
    log.label("a", "left", 1.234)
    log.label("b", "right")
    log.undo()
    events, bad = read_events(tmp_path / "x.jsonl")
    assert [e["type"] for e in events] == ["label", "label", "undo"] and bad == 0
    assert events[0]["sec"] == 1.23 and events[1]["sec"] is None
    # a new LabelLog object (e.g. after a restart) sees the same state
    again = LabelLog(tmp_path / "x.jsonl")
    assert {i: e["label"] for i, e in again.current().items()} == {"a": "left"}
    assert again.last_label()["image_id"] == "a"


def test_log_rejects_unknown_labels(tmp_path):
    with pytest.raises(ValueError):
        LabelLog(tmp_path / "x.jsonl").label("a", "sideways")


def test_truncated_line_is_skipped_not_fatal(tmp_path):
    p = tmp_path / "x.jsonl"
    log = LabelLog(p)
    log.label("a", "left")
    with p.open("a") as f:
        f.write('{"type": "label", "image_id": "b", "lab')  # machine died mid-write
    events, bad = read_events(p)
    assert len(events) == 1 and bad == 1
    log.label("c", "right")  # labelling continues after the damaged line
    assert set(LabelLog(p).current()) == {"a", "c"}


def test_load_all_and_adjudication(tmp_path):
    LabelLog(tmp_path / "alice.jsonl").label("a", "left")
    LabelLog(tmp_path / "bob.jsonl").label("a", "right")
    LabelLog(tmp_path / "adjudication.jsonl").label("a", "none")
    labels, full, bad = load_all(tmp_path)
    assert labels == {"alice": {"a": "left"}, "bob": {"a": "right"}}  # adjudication kept separate
    assert load_adjudication(tmp_path) == {"a": "none"}
    assert load_all(tmp_path / "missing") == ({}, {}, {})
