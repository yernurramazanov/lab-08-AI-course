"""Q-learning that can stop after any day and continue later exactly where it stopped.

The loop body is the one of ``lab08_core.run_q_learning``, line for line. What that function
keeps in local variables (the table, the visit counts, the shop, the agent's random stream) is
kept here in a ``TrainingState`` so that it can be written to a checkpoint between sessions.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    """Everything that fixes which table a run produces, apart from the number of days."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        """Reject settings outside the ranges of the README contract."""
        if isinstance(self.fee, bool) or not isinstance(self.fee, int) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if math.isnan(self.half_life) or self.half_life <= 0:
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> core.ShopParams:
        """The shop these settings train on."""
        return core.ShopParams(order_fixed_cost=self.fee)


@dataclass(frozen=True)
class TrainingState:
    """All a learner needs to continue: settings, days so far, table, counts and both streams.

    Attributes:
        settings: The run's settings.
        days_trained: Days played over all sessions so far.
        q: The table, ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: Updates so far of each (state, action) pair; they set the next step size.
        env_state: ``InventoryEnv.get_state()``: stock, day of the episode, demand stream.
        agent_rng_state: ``bit_generator.state`` of the agent's exploration stream.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]


def initial_state(settings: Settings) -> TrainingState:
    """The state before day 1, built exactly as ``run_q_learning`` builds it."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = core.InventoryEnv(params)
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    env.reset(seed=env_seed)
    return TrainingState(settings, 0, q, visits, env.get_state(),
                         agent_rng.bit_generator.state)


def train(state: TrainingState, days: int) -> TrainingState:
    """Play ``days`` more days from ``state`` and return the new state (``state`` is unchanged).

    Training A days and then B days gives the same table, bit for bit, as A + B days at once,
    because everything the next day depends on is part of ``TrainingState``.
    """
    if days < 0:
        raise ValueError("days must not be negative")
    settings = state.settings
    params = settings.params
    mask = core.legal_mask(params)
    q = state.q.copy()
    visits = state.visits.copy()
    env = core.InventoryEnv(params)
    env.set_state(state.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state.agent_rng_state
    current = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, current, settings.epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = settings.alpha / (1.0 + visits[current, action] / settings.half_life)
        visits[current, action] += 1
        q_update(q, current, action, reward, next_state, step, GAMMA, mask)
        current = next_state
        if terminated or truncated:
            current, _ = env.reset()  # seed=None keeps the demand stream going
    return replace(state, days_trained=state.days_trained + days, q=q, visits=visits,
                   env_state=env.get_state(), agent_rng_state=agent_rng.bit_generator.state)


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that the README defines."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(state: TrainingState) -> dict[str, Any]:
    """The report of ``python -m shoplearn evaluate``: score, optimum, regret, policy, hash."""
    params = state.settings.params
    mask = core.legal_mask(params)
    policy = core.greedy_policy(state.q, mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": state.days_trained,
        "fee": state.settings.fee,
        "seed": state.settings.seed,
        "alpha": state.settings.alpha,
        "half_life": state.settings.half_life,
        "epsilon": state.settings.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(state.q),
    }


def compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """The report of ``python -m shoplearn compare``: the three Lab 07 routes on one shop."""
    params = core.ShopParams(order_fixed_cost=fee)
    result = core.compare_strategies(params, GAMMA, backup=bellman_backup,
                                     choose_action=epsilon_greedy, update=q_update,
                                     q_steps=days, seeds=tuple(range(n_seeds)))
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": result.rows()}
