"""Command line of ``python -m shoplearn``: train, evaluate, compare.

Every expected failure (a bad argument, a missing or damaged checkpoint, a resume whose settings
do not match) ends with a one-line message on standard error and a non-zero exit code, never a
traceback, and in that case ``--out`` is not written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, compare, evaluate, initial_state, train

EXIT_USAGE = 2  # what argparse itself uses for a bad command line
EXIT_FAILURE = 1


class UsageError(Exception):
    """A command line that parses but cannot be carried out (e.g. a resume that does not match)."""


# --- argument types: each turns text into a value or says what is wrong ----------------------

def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The parser of all three commands."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Train, save, resume and evaluate a Q-learning shop manager (gamma = 0.95).")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = commands.add_parser("train", help="train for N days and save a checkpoint")
    p.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, >= 0")
    p.add_argument("--days", type=_int_at_least(1), required=True,
                   help="days to train in this run, >= 1")
    p.add_argument("--seed", type=_int_at_least(0), required=True, help="seed, >= 0")
    p.add_argument("--out", required=True, help="checkpoint file to write")
    p.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    p.add_argument("--alpha", type=_alpha, help="first step size in (0, 1], default 0.5")
    p.add_argument("--half-life", type=_half_life,
                   help="step-size half-life in visits, > 0 or inf, default 50")
    p.add_argument("--epsilon", type=_epsilon, help="exploration in [0, 1], default 0.2")

    p = commands.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    p.add_argument("file", metavar="FILE", help="checkpoint to evaluate")

    p = commands.add_parser("compare", help="run the three routes of Lab 07")
    p.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, >= 0")
    p.add_argument("--days", type=_int_at_least(1), required=True,
                   help="days of Q-learning per seed, >= 1")
    p.add_argument("--n-seeds", type=_int_at_least(2), required=True,
                   help="number of seeds 0..K-1, >= 2")
    return parser


# --- commands ----------------------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    """Infinite floats as the string "inf", so that the output is strict JSON."""
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _cmd_train(args: argparse.Namespace) -> None:
    out_dir = Path(args.out).parent
    if not out_dir.is_dir():
        raise UsageError(f"cannot write --out {args.out}: folder {out_dir} does not exist")
    if Path(args.out).is_dir():
        raise UsageError(f"--out {args.out} is a directory, not a file")
    given ={"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume is None:
        defaults = Settings(fee=args.fee, seed=args.seed)
        settings = Settings(fee=args.fee, seed=args.seed,
                            **{k: defaults.__dict__[k] if v is None else v
                               for k, v in given.items()})
        state = initial_state(settings)
    else:
        state = checkpoint.load(args.resume)
        saved = state.settings
        wanted = {"fee": args.fee, "seed": args.seed, **given}
        for name, value in wanted.items():
            if value is not None and value != getattr(saved, name):
                flag = "--" + name.replace("_", "-")
                raise UsageError(f"{flag} {value} does not match the checkpoint "
                                 f"{args.resume} ({flag} {getattr(saved, name)})")
    new_state = train(state, args.days)
    checkpoint.save(args.out, new_state)
    print(f"trained {args.days} days (total {new_state.days_trained}), saved {args.out}")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    report = evaluate(checkpoint.load(args.file))
    print(json.dumps({k: _json_safe(v) for k, v in report.items()}, allow_nan=False))


def _cmd_compare(args: argparse.Namespace) -> None:
    print(json.dumps(compare(args.fee, args.days, args.n_seeds), allow_nan=False))


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    args = build_parser().parse_args(argv)  # exits with code 2 and a message on a bad line
    handler = {"train": _cmd_train, "evaluate": _cmd_evaluate, "compare": _cmd_compare}
    try:
        handler[args.command](args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except OSError as exc:
        print(f"error: {exc.filename or ''}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_FAILURE
    except KeyboardInterrupt:
        print("interrupted; nothing was written", file=sys.stderr)
        return 130
    return 0
