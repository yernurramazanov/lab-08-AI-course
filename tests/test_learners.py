"""The three Lab 07 functions."""

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_checks_pass():
    core.check_bellman_backup(bellman_backup)
    core.check_bellman_backup(bellman_backup, core.ShopParams(order_fixed_cost=200))
    core.check_q_learning(epsilon_greedy, q_update)


def test_backup_marks_orders_that_do_not_fit():
    params = core.ShopParams()
    p_next, reward = core.transition_model(params)
    mask = core.legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.isneginf(q[~mask]).all()
    assert np.isfinite(q[mask]).all()


def test_greedy_ties_go_to_the_smaller_order():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    q[4, 2] = q[4, 5] = 7.0
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 2


def test_epsilon_greedy_never_draws_an_order_that_does_not_fit():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    rng = np.random.default_rng(1)
    for stock in range(11):
        assert all(mask[stock, epsilon_greedy(q, stock, 1.0, mask, rng)] for _ in range(50))


def test_value_iteration_reaches_the_optimum():
    params = core.ShopParams(order_fixed_cost=200)
    vi = core.run_value_iteration(params, 0.95, bellman_backup)
    for level in range(params.capacity + 1):
        assert core.score_policy(params, core.order_up_to_policy(params, level), 0.95) \
            <= vi.score + 1e-6
