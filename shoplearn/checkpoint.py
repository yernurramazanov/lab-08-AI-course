"""Reading and writing a ``TrainingState`` as a JSON checkpoint.

Layout of the file (one JSON object)::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "data": {...}}

``sha256`` is the hash of ``data`` written canonically (sorted keys, no spaces), so a file that
was truncated or edited by hand is reported as damaged instead of being trained on. Floats are
written with ``repr`` precision, which ``json`` reads back to the identical bits; ``-inf`` in the
table (orders that do not fit) is written as ``null``. ``half_life`` may be ``Infinity``.

Writing goes to a temporary file in the same folder that then replaces the target, so a crash
or an error never leaves a half-written checkpoint behind.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.training import Settings, TrainingState

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that is missing, damaged or of a version this program does not read."""


def _canonical(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def to_dict(state: TrainingState) -> dict[str, Any]:
    """The ``data`` part of a checkpoint, as plain JSON values."""
    s = state.settings
    q = [[None if np.isneginf(x) else float(x) for x in row] for row in state.q]
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": s.half_life, "epsilon": s.epsilon},
        "days_trained": state.days_trained,
        "q": q,
        "visits": [[int(x) for x in row] for row in state.visits],
        "env": state.env_state,
        "agent_rng": state.agent_rng_state,
    }


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def from_dict(data: dict[str, Any]) -> TrainingState:
    """Rebuild and validate a state from the ``data`` part of a checkpoint.

    Raises:
        ValueError, KeyError, TypeError: If anything is missing, of the wrong type or shape,
            or outside its range.
    """
    raw = data["settings"]
    settings = Settings(fee=_as_int(raw["fee"], "fee"), seed=_as_int(raw["seed"], "seed"),
                        alpha=_as_float(raw["alpha"], "alpha"),
                        half_life=_as_float(raw["half_life"], "half_life"),
                        epsilon=_as_float(raw["epsilon"], "epsilon"))
    days = _as_int(data["days_trained"], "days_trained")
    if days < 0:
        raise ValueError("days_trained is negative")
    mask = core.legal_mask(settings.params)

    rows = data["q"]
    if len(rows) != mask.shape[0] or any(len(r) != mask.shape[1] for r in rows):
        raise ValueError(f"q must have shape {mask.shape}")
    q = np.full(mask.shape, -np.inf)
    for (s, a), legal in np.ndenumerate(mask):
        value = rows[s][a]
        if legal:
            q[s, a] = _as_float(value, f"q[{s}][{a}]")
            if not np.isfinite(q[s, a]):
                raise ValueError(f"q[{s}][{a}] is not finite")
        elif value is not None:
            raise ValueError(f"q[{s}][{a}] is an order that does not fit and must be null")

    counts = data["visits"]
    if len(counts) != mask.shape[0] or any(len(r) != mask.shape[1] for r in counts):
        raise ValueError(f"visits must have shape {mask.shape}")
    visits = np.zeros(mask.shape)
    for (s, a), _ in np.ndenumerate(mask):
        n = _as_int(counts[s][a], f"visits[{s}][{a}]")
        if n < 0:
            raise ValueError("a visit count is negative")
        visits[s, a] = n
    if visits.sum() != days:
        raise ValueError("the visit counts do not add up to days_trained")

    env = core.InventoryEnv(settings.params)
    env.set_state(data["env"])  # raises ValueError on anything get_state could not return
    env_state = env.get_state()
    if env_state["stock"] is None or env_state["rng"] is None:
        raise ValueError("the saved shop was never started")
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = data["agent_rng"]
    return TrainingState(settings, days, q, visits, env_state, agent_rng.bit_generator.state)


def save(path: str | os.PathLike[str], state: TrainingState) -> None:
    """Write ``state`` to ``path`` atomically (the old file stays intact if anything fails)."""
    data = to_dict(state)
    doc = {"format": FORMAT, "version": VERSION,
           "sha256": hashlib.sha256(_canonical(data).encode()).hexdigest(), "data": data}
    target = Path(path)
    folder = target.parent if str(target.parent) else Path(".")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read and check a checkpoint.

    Raises:
        CheckpointError: With a short message saying what is wrong with the file.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {path} does not exist") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint {path} is a directory, not a file") from None
    except UnicodeDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged: not a text file") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc.strerror}") from None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(
            f"checkpoint {path} is damaged: not valid JSON (truncated?)") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if doc.get("version") != VERSION:
        raise CheckpointError(f"checkpoint {path} has format version {doc.get('version')!r}; "
                              f"this program reads version {VERSION} only")
    data = doc.get("data")
    if not isinstance(data, dict) or not isinstance(doc.get("sha256"), str):
        raise CheckpointError(f"checkpoint {path} is damaged: data or checksum missing")
    if hashlib.sha256(_canonical(data).encode()).hexdigest() != doc["sha256"]:
        raise CheckpointError(f"checkpoint {path} is damaged: checksum does not match")
    try:
        return from_dict(data)
    except KeyError as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: missing entry {exc}") from None
    except (TypeError, ValueError, IndexError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: {exc}") from None
