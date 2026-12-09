"""Saving and loading checkpoints, and every way a file can be wrong."""

import json

import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, initial_state, train


@pytest.fixture
def saved(tmp_path):
    state = train(initial_state(Settings(fee=200, seed=1, half_life=float("inf"))), 250)
    path = tmp_path / "run.json"
    checkpoint.save(path, state)
    return path, state


def test_round_trip_is_exact(saved):
    path, state = saved
    loaded = checkpoint.load(path)
    assert loaded.q.tobytes() == state.q.tobytes()
    assert loaded.settings == state.settings
    assert train(loaded, 123).q.tobytes() == train(state, 123).q.tobytes()


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0, 1, 100, 0.5, 0.99])
def test_truncated_file(saved, keep):
    path, _ = saved
    text = path.read_text()
    path.write_text(text[: int(keep if keep >= 1 else len(text) * keep)])
    with pytest.raises(CheckpointError, match="damaged|not a shoplearn"):
        checkpoint.load(path)


def test_binary_garbage(tmp_path):
    path = tmp_path / "x.json"
    path.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_edited_value_breaks_the_checksum(saved):
    path, _ = saved
    doc = json.loads(path.read_text())
    doc["data"]["days_trained"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_other_format_version(saved):
    path, _ = saved
    doc = json.loads(path.read_text())
    doc["version"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version 99"):
        checkpoint.load(path)


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


@pytest.mark.parametrize("damage", [
    lambda d: d["q"].pop(),
    lambda d: d["q"][0].__setitem__(0, "x"),
    lambda d: d["q"][10].__setitem__(10, 1.0),
    lambda d: d["visits"][0].__setitem__(0, -1),
    lambda d: d["env"].__setitem__("stock", 99),
    lambda d: d["agent_rng"].__setitem__("bit_generator", "nope"),
    lambda d: d["settings"].__setitem__("alpha", 7),
    lambda d: d.pop("visits"),
])
def test_consistent_checksum_but_invalid_content(saved, damage):
    """A file rewritten with a fresh checksum is still validated field by field."""
    path, _ = saved
    doc = json.loads(path.read_text())
    damage(doc["data"])
    import hashlib
    doc["sha256"] = hashlib.sha256(checkpoint._canonical(doc["data"]).encode()).hexdigest()
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_failed_save_keeps_the_old_file(saved, monkeypatch):
    path, state = saved
    before = path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.json, "dump", boom)
    with pytest.raises(OSError):
        checkpoint.save(path, train(state, 5))
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == [path.name]
