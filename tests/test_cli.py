"""The command line, run as the README says: python -m shoplearn ..."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn.cli import main
from shoplearn.training import Settings

from conftest import reference_q

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "shoplearn", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def evaluate(path) -> dict:
    result = run("evaluate", str(path))
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_train_resume_evaluate_end_to_end(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert run("train", "--fee", "200", "--days", "700", "--seed", "4", "--out", str(a)) \
        .returncode == 0
    r = run("train", "--fee", "200", "--days", "500", "--seed", "4", "--out", str(a),
            "--resume", str(a))
    assert r.returncode == 0, r.stderr
    assert run("train", "--fee", "200", "--days", "1200", "--seed", "4", "--out", str(b)) \
        .returncode == 0
    ra, rb = evaluate(a), evaluate(b)
    assert ra == rb
    q = reference_q(Settings(fee=200, seed=4), 1200)
    assert ra["q_sha256"] == hashlib.sha256(
        np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert ra["days_trained"] == 1200 and ra["fee"] == 200 and ra["seed"] == 4
    assert len(ra["policy"]) == 11 and all(isinstance(x, int) for x in ra["policy"])
    assert ra["regret"] == pytest.approx(ra["optimum"] - ra["score"])
    assert ra["regret"] >= -1e-6


def test_same_command_same_table(tmp_path):
    for name in ("x.json", "y.json"):
        assert main(["train", "--fee", "50", "--days", "300", "--seed", "9",
                     "--half-life", "inf", "--out", str(tmp_path / name)]) == 0
    assert (tmp_path / "x.json").read_bytes() == (tmp_path / "y.json").read_bytes()


def test_resume_takes_saved_settings_when_not_given(tmp_path):
    a = tmp_path / "a.json"
    common = ["--fee", "10", "--seed", "2"]
    assert main(["train", *common, "--days", "150", "--alpha", "0.3", "--epsilon", "0.5",
                 "--half-life", "inf", "--out", str(a)]) == 0
    assert main(["train", *common, "--days", "50", "--resume", str(a), "--out", str(a)]) == 0
    assert main(["train", *common, "--days", "50", "--alpha", "0.3", "--resume", str(a),
                 "--out", str(a)]) == 0
    expected = reference_q(Settings(10, 2, 0.3, float("inf"), 0.5), 250)
    from shoplearn import checkpoint
    assert checkpoint.load(a).q.tobytes() == expected.tobytes()


@pytest.mark.parametrize("extra", [
    ["--fee", "201", "--seed", "0"], ["--fee", "200", "--seed", "1"],
    ["--fee", "200", "--seed", "0", "--alpha", "0.4"],
    ["--fee", "200", "--seed", "0", "--half-life", "inf"],
    ["--fee", "200", "--seed", "0", "--epsilon", "0.1"],
])
def test_resume_mismatch_is_refused(tmp_path, capsys, extra):
    a, out = tmp_path / "a.json", tmp_path / "out.json"
    assert main(["train", "--fee", "200", "--seed", "0", "--days", "10", "--out", str(a)]) == 0
    capsys.readouterr()
    assert main(["train", *extra, "--days", "5", "--resume", str(a), "--out", str(out)]) != 0
    err = capsys.readouterr().err
    assert "does not match" in err and "Traceback" not in err
    assert not out.exists()


@pytest.mark.parametrize("bad", [
    ["--days", "0"], ["--days", "1.5"], ["--days", "x"], ["--fee", "-1"], ["--seed", "-3"],
    ["--alpha", "0"], ["--alpha", "1.01"], ["--alpha", "nan"], ["--half-life", "0"],
    ["--half-life", "-inf"], ["--epsilon", "-0.01"], ["--epsilon", "1.5"],
])
def test_bad_arguments_give_a_short_error(tmp_path, bad):
    out = tmp_path / "out.json"
    args = {"--fee": "200", "--days": "10", "--seed": "0"}
    args[bad[0]] = bad[1]
    flat = [x for kv in args.items() for x in kv] + [bad[0], bad[1]] * (bad[0] not in
                                                                         ("--fee", "--days",
                                                                          "--seed"))
    result = run("train", *flat, "--out", str(out))
    assert result.returncode != 0
    assert "error" in result.stderr and "Traceback" not in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("args", [
    [], ["train", "--fee", "1", "--seed", "0", "--out", "x.json"], ["evaluate"],
    ["compare", "--fee", "200", "--days", "10", "--n-seeds", "1"], ["fly"],
])
def test_missing_or_unknown_arguments(args):
    result = run(*args)
    assert result.returncode != 0
    assert "error" in result.stderr and "Traceback" not in result.stderr


def test_damaged_checkpoints_give_a_short_error(tmp_path):
    good = tmp_path / "good.json"
    assert main(["train", "--fee", "0", "--seed", "0", "--days", "20", "--out", str(good)]) == 0
    trunc = tmp_path / "trunc.json"
    trunc.write_bytes(good.read_bytes()[:-40])
    out = tmp_path / "out.json"
    for path in (tmp_path / "missing.json", trunc, tmp_path):
        for cmd in (["evaluate", str(path)],
                    ["train", "--fee", "0", "--seed", "0", "--days", "1", "--resume",
                     str(path), "--out", str(out)]):
            result = run(*cmd)
            assert result.returncode != 0, cmd
            assert result.stderr.startswith("error:") and "Traceback" not in result.stderr
            assert len(result.stderr.splitlines()) == 1
    assert not out.exists()


def test_damaged_resume_leaves_the_target_untouched(tmp_path):
    good = tmp_path / "good.json"
    assert main(["train", "--fee", "0", "--seed", "0", "--days", "20", "--out", str(good)]) == 0
    before = good.read_bytes()
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert main(["train", "--fee", "0", "--seed", "0", "--days", "1", "--resume", str(bad),
                 "--out", str(good)]) != 0
    assert good.read_bytes() == before


def test_missing_output_folder(tmp_path, capsys):
    out = tmp_path / "no" / "such" / "dir.json"
    assert main(["train", "--fee", "0", "--seed", "0", "--days", "1", "--out", str(out)]) != 0
    assert "does not exist" in capsys.readouterr().err


def test_compare_prints_three_routes():
    result = run("compare", "--fee", "200", "--days", "300", "--n-seeds", "2")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    assert [r["route"] for r in report["routes"]] == \
        ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()
    vi = report["routes"][1]
    assert vi["regret_mean"] == 0.0 and vi["score_mean"] == report["optimum"]
