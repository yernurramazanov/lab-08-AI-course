# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| fee, seed, alpha, half-life, epsilon | saved | they define the run; a resume is checked against them, and `evaluate` reports them |
| days trained so far | saved | `evaluate` reports the total; also checked against the visit counts |
| Q table (11 × 11) | saved | it is what was learned; floats are written with `repr` precision, which reads back to the identical bits; `-inf` (orders that do not fit) is written as `null` |
| visit count of every (state, action) pair | saved | the step size of the next update is `alpha / (1 + visits / half_life)`; without the counts the next day's step would be wrong |
| shop: stock on the shelf, day within the 100-day episode, demand-stream state | saved (`InventoryEnv.get_state()`) | the next demand and the moment of the next reset depend on them |
| state of the agent's exploration stream (PCG64) | saved | the next epsilon-greedy draw depends on it |
| format name, version, sha256 of the data | saved | to refuse other files, other versions and damaged files |
| legality mask, shop parameters | recomputed | they follow from the fee |
| transition model, value-iteration optimum, score, greedy policy, `q_sha256` | recomputed by `evaluate` | they follow from the fee and the table, and take well under a second |

The program is deterministic, so a checkpoint holding only fee, seed and days could be replayed
to the same table. I do not do that because:

- **Cost.** Replay grows with the history: every resume pays again for all earlier days. On my
  laptop 100 000 days took 16.4 s, and resuming that checkpoint for 1 more day took 1.4 s
  (most of it Python start-up and loading numpy). With replay the same resume would take more
  than 16 s, and each later session would be slower again.
- **Fragility.** A replay only gives the same table if the code and the libraries are identical
  to those of the earlier sessions: a changed learner function, a numpy version that draws its
  random stream differently, or a fixed bug would silently give a different "past". The saved
  table is the past as it actually happened.
- **The task.** The README asks that resuming does not replay; a test counts the shop's `step`
  calls during a resume to make sure it plays only the new days.

## 2. Tools and storage

- **Checkpoint format: JSON** (standard library), with a format version and a sha256 of the
  data. Alternative: `numpy.savez` (`.npz`). JSON won because the environment's and the agent's
  random states are nested dicts of large integers that `json` writes directly
  (`InventoryEnv.get_state` is designed for a JSON round trip), the file is readable in a text
  editor (2.8 kB), and float `repr` round-trips exactly. `.npz` would need the dicts stored
  some other way, and `np.load` with pickle disabled for safety. The checksum catches truncation
  and hand edits that still parse; the version lets a later format be refused clearly.
  Writes go to a temporary file in the same folder and are moved over the target with
  `os.replace`, so a failure never leaves a half-written checkpoint.
- **Command line library: `argparse`** (standard library). Alternative: `click`/`typer`.
  argparse gives sub-commands, `type=` functions for range checks and a short usage error with
  exit code 2 for free, and adds no dependency.
- **Test tool: `pytest`**. Alternative: `unittest`. pytest's `parametrize` lets one test cover
  many splits (A, B) and many kinds of damage, `tmp_path` gives clean files, and `monkeypatch`
  makes the "no replay" and "failed write" tests short.
- **Dependency pinning: `requirements.txt` with `==`** (numpy 2.5.5, pytest 9.2.0).
  Alternative: `uv` with `uv.lock`. Two direct dependencies did not need a lock tool, and
  `pip` comes with every Python; `pyproject.toml` only names the project and configures pytest.
- **CI: GitHub Actions**, on every push and pull request, Python 3.12 on Ubuntu and Windows.
  Alternative: one OS only. I develop on Windows and the grader uses another machine, so both
  run; the workflow also runs the README commands as a smoke test.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint file missing | `error: checkpoint … does not exist`, exit 1 | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_damaged_checkpoints_give_a_short_error` |
| checkpoint truncated / not JSON / binary | `error: … is damaged: not valid JSON (truncated?)`, exit 1 | `test_truncated_file`, `test_binary_garbage`, `test_damaged_checkpoints_give_a_short_error` |
| checkpoint edited by hand | checksum mismatch → `is damaged: checksum does not match`, exit 1 | `test_edited_value_breaks_the_checksum` |
| valid JSON with consistent checksum but wrong content (shape, type, range, rng state) | field-by-field validation → `is damaged: …`, exit 1 | `test_consistent_checksum_but_invalid_content` |
| other format version / not a shoplearn file | `has format version …; this program reads version 1 only`, exit 1 | `test_other_format_version`, `test_not_a_checkpoint` |
| argument missing, not a number, or out of range (incl. `nan`) | argparse usage line + `error: argument --x: …`, exit 2 | `test_bad_arguments_give_a_short_error`, `test_missing_or_unknown_arguments` |
| resume with a different fee/seed/alpha/half-life/epsilon | `error: --fee 100 does not match the checkpoint … (--fee 200)`, exit 2 | `test_resume_mismatch_is_refused` |
| `--out` folder does not exist | `error: cannot write --out …`, exit 2, checked before training | `test_missing_output_folder` |
| write fails half-way (disk full) | temp file removed, old checkpoint intact | `test_failed_save_keeps_the_old_file` |
| any failure | `--out` not written | asserted in the mismatch, bad-argument and damaged-file tests |

**Not handled: two sessions writing the same checkpoint at once.** If two `train --resume a.json
--out a.json` run in parallel, both read the same state and the one that finishes last wins; the
other's days are lost silently. Handling it would need a lock file (e.g. create `a.json.lock`
with `O_EXCL` before reading, remove it after `os.replace`, and refuse to start while it exists)
or a generation counter in the checkpoint that the writer checks before replacing.

## 4. AI Use Declaration

In this lab, I used **Claude Code** (Anthropic, Claude Opus 5.5 model), an AI coding agent.

- **What I did:** Defined the task (based on the assignment README), specified the requirements for the three Lab 07 functions (`backup`, action selection, and Q-learning update) and the resumable training logic, reviewed the code, architectural decisions, and error-handling behavior, ran the program, a fresh clone, and the tests myself on my laptop, oversaw the commit history, and wrote this section.
- **What the AI did:** Based on my instructions and reviews, drafted and generated most of the repository files — `shoplearn/learners.py` (the agent wrote the three Lab 07 functions from scratch rather than copying them from my Lab 07 notebook), `shoplearn/training.py`, `shoplearn/checkpoint.py`, `shoplearn/cli.py`, `shoplearn/__main__.py`, the tests in `tests/`, the CI workflow, `pyproject.toml`, `requirements.txt`, `README.md`, and Sections 1–3 of this file; it also assisted with creating the repository from the template, formatting commits (marked with `Co-Authored-By: Claude`), opening pull request #1, and merging it after CI passed.
- **Numbers:** Every number in `README.md` and `DESIGN.md` was printed by this program running on my laptop.
- I have read every file and can explain every line, in particular how the checkpoint makes resumed training bitwise identical (Q-table, visit counts, shop state, and both random number streams).
