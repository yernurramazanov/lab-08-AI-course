"""The three learning functions of Lab 07: one value-iteration backup, epsilon-greedy, Q-update.

Shapes follow ``lab08_core``: ``q`` and ``mask`` are ``(states, actions)``, ``p_next`` is
``(actions, states, next_states)``, ``reward`` is ``(states, actions)``.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One-step lookahead ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Orders that do not fit (``mask`` False) get ``-inf`` so that no max ever picks them.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best one.

    Always draws exactly one ``rng.random()`` and, when exploring, one ``rng.integers``, so the
    random stream it consumes depends only on the draws, never on the values in ``q``. Ties in
    the greedy choice go to the smaller order (``argmax`` returns the first maximum).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move ``q[state, action]`` a step ``alpha`` towards ``reward + gamma * max_a' q[next, a']``.

    The max runs over legal orders of ``next_state`` only. Changes ``q`` in place, one entry.
    """
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
