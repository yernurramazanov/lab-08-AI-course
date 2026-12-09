# shoplearn — a Q-learning shop manager that remembers

Lab 08, Reinforcement Learning, Narxoz University.

`shoplearn` trains the tabular Q-learner of Lab 07 on the one-product shop of `lab08_core.py`,
saves everything it needs to a checkpoint, and continues from that checkpoint in a later session.
Training A days and then resuming for B days gives the **same table, bit for bit**, as training
A + B days in one go, and the resume does not replay the first A days. The discount factor is
γ = 0.95 everywhere.

## Install (Python 3.12)

From a fresh clone, in the repository root:

```bash
git clone https://github.com/yernurramazanov/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
source .venv/bin/activate           # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt     # exact pins: numpy and pytest
```

Nothing needs to be installed as a package: `python -m shoplearn` works from the repository root.

## Train, resume, evaluate

```bash
mkdir checkpoints                    # the folder for --out must exist

# 1000 days with delivery fee 200 and seed 0
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out checkpoints/run.json

# a later session: 2000 more days from where it stopped (3000 in total)
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume checkpoints/run.json --out checkpoints/run.json

# how good is the greedy policy of the saved table?
python -m shoplearn evaluate checkpoints/run.json
```

`evaluate` prints one JSON object. With the commands above it printed:

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2, "score": 5432.083278649932, "optimum": 6065.478214693592, "regret": 633.39493604366, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

Training 3000 days in one run (`--days 3000` without `--resume`) prints the same `q_sha256`.

Compare the three routes of Lab 07 (order-up-to sweep, value iteration, Q-learning) over seeds
0 … K−1:

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Command reference

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |
| `--n-seeds` | seeds for `compare` | integer ≥ 2 | required |

With `--resume`, `--fee` and `--seed` must match the checkpoint; `--alpha`, `--half-life` and
`--epsilon` may be left out (the saved values apply) and must match if given. `--out` may be the
same file as `--resume`.

`evaluate` reports `days_trained`, `fee`, `seed`, the saved `alpha`, `half_life` (`"inf"` when
infinite) and `epsilon`, `score` (`score_policy` of the greedy policy), `optimum` (value
iteration with this repository's `bellman_backup`), `regret = optimum − score`, `policy` (the order
for stock 0 … 10) and `q_sha256`.

### Errors

A missing, truncated, damaged or wrong-version checkpoint, an argument that is missing or out of
range, or a resume whose settings do not match the checkpoint gives a one-line message on
standard error and a non-zero exit code (2 for a bad command line or mismatch, 1 for a bad
file), with no traceback. `--out` is not written in that case.

```
$ python -m shoplearn train --fee 100 --days 5 --seed 0 --resume checkpoints/run.json --out checkpoints/run.json
error: --fee 100 does not match the checkpoint checkpoints/run.json (--fee 200)
```

## Tests

```bash
python -m pytest
```

74 tests, about 45 s. They check the learner functions, that split training equals one run of
`run_q_learning` bit for bit (including splits at the 100-day episode end), that a resume plays
only the new days, every kind of damaged checkpoint, and the command line as a subprocess.
GitHub Actions runs them on every push, on Ubuntu and Windows
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

## Layout

```
lab08_core.py           the supplied shop and harness (unchanged)
shoplearn/learners.py   bellman_backup, epsilon_greedy, q_update (from Lab 07)
shoplearn/training.py   TrainingState, train (the run_q_learning loop, resumable), evaluate, compare
shoplearn/checkpoint.py JSON checkpoint: version, checksum, validation, atomic write
shoplearn/cli.py        argument parsing and error messages
tests/                  pytest suite
DESIGN.md               design notes
```

Checkpoints go in `checkpoints/`, which git ignores.
