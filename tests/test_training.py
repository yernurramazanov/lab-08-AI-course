"""The part that remembers: resuming must give the same table as training at once."""

import numpy as np
import pytest

import lab08_core as core
from shoplearn.training import Settings, initial_state, train

from conftest import reference_q


@pytest.mark.parametrize("fee,seed,alpha,half_life,epsilon", [
    (200, 0, 0.5, 50.0, 0.2),
    (0, 5, 1.0, float("inf"), 0.0),
    (75, 11, 0.1, 3.0, 1.0),
])
def test_one_run_equals_run_q_learning(fee, seed, alpha, half_life, epsilon):
    s = Settings(fee, seed, alpha, half_life, epsilon)
    got = train(initial_state(s), 437).q
    assert got.tobytes() == reference_q(s, 437).tobytes()


@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 100), (100, 1), (150, 250),
                                 (1, 499), (299, 301)])
def test_split_training_is_bit_identical(settings, a, b):
    once = train(initial_state(settings), a + b)
    twice = train(train(initial_state(settings), a), b)
    assert twice.q.tobytes() == once.q.tobytes()
    assert np.array_equal(twice.visits, once.visits)
    assert twice.env_state == once.env_state
    assert twice.agent_rng_state == once.agent_rng_state
    assert twice.days_trained == a + b


def test_many_sessions_equal_one(settings):
    state = initial_state(settings)
    for days in (37, 63, 100, 1, 299):
        state = train(state, days)
    assert state.q.tobytes() == reference_q(settings, 500).tobytes()


def test_resume_does_not_replay_earlier_days(settings, monkeypatch):
    state = train(initial_state(settings), 300)
    calls = 0
    original = core.InventoryEnv.step

    def counting_step(self, action):
        nonlocal calls
        calls += 1
        return original(self, action)

    monkeypatch.setattr(core.InventoryEnv, "step", counting_step)
    train(state, 7)
    assert calls == 7


def test_train_does_not_change_its_input(settings):
    state = train(initial_state(settings), 50)
    before = state.q.copy()
    train(state, 50)
    assert state.q.tobytes() == before.tobytes()
    assert state.days_trained == 50


@pytest.mark.parametrize("kwargs", [
    {"fee": -1, "seed": 0}, {"fee": 0, "seed": -1}, {"fee": 0, "seed": 0, "alpha": 0.0},
    {"fee": 0, "seed": 0, "alpha": 1.5}, {"fee": 0, "seed": 0, "half_life": 0.0},
    {"fee": 0, "seed": 0, "epsilon": -0.1}, {"fee": 0, "seed": 0, "half_life": float("nan")},
])
def test_settings_reject_values_outside_the_contract(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
