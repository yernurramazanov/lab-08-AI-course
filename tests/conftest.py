"""Shared helpers for the tests."""

import numpy as np
import pytest

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``lab08_core.run_q_learning`` ends with (captured through the update hook)."""
    seen: list[np.ndarray] = []

    def update(q, *args):
        if not seen:
            seen.append(q)
        q_update(q, *args)

    core.run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, update,
                        settings.alpha, settings.half_life, settings.epsilon)
    return seen[0]


@pytest.fixture
def settings() -> Settings:
    return Settings(fee=200, seed=3)
