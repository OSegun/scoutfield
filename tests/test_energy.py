"""
The move set, the energy model and the stopping rule.

Every planner pays these costs. A planner that paid less would be advantaged through
the interface, and every comparison would be wrong in its favour.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scoutfield.envs.energy import MOVE_NAMES, MOVES, dearest_move_cost, is_exhausted, step_cost
from tests.test_field_env import make_env, run_episode


def _energy():
    from scoutfield.config import load_config

    return load_config("configs/ppo_field32.yaml").section("env")["energy"]


def test_eight_unit_moves_in_compass_order():
    """T-E1: N, NE, E, SE, S, SW, W, NW as indices 0 to 7; no stay action."""
    assert MOVE_NAMES == ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    assert MOVES == ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
    assert (0, 0) not in MOVES
    assert all(max(abs(dr), abs(dc)) == 1 for dr, dc in MOVES)


def test_step_costs_from_the_config():
    """T-E2: straight hover + translate; diagonal hover + translate * sqrt(2)."""
    e = _energy()
    assert step_cost(1.0, e["hover"], e["translate"]) == pytest.approx(1.6)
    assert step_cost(math.sqrt(2), e["hover"], e["translate"]) == pytest.approx(1.0 + 0.6 * 2 ** 0.5)
    assert dearest_move_cost(e["hover"], e["translate"]) == pytest.approx(1.8485, abs=1e-4)


def test_stopping_rule_is_inclusive():
    e = _energy()
    dear = dearest_move_cost(e["hover"], e["translate"])
    assert is_exhausted(dear, e["hover"], e["translate"])
    assert not is_exhausted(dear + 1e-9, e["hover"], e["translate"])


def test_a_lawnmower_episode_at_the_configured_budget():
    """T-E3: 399 straight steps of 1.6, then 1.6 left, which cannot pay for a diagonal.

    With the start cell, 400 distinct cells are seen: coverage 400 / 1024 = 0.3906,
    the analytic ceiling.
    """
    from scoutfield.planners.baselines import LawnmowerPlanner

    env = make_env(seed=0)
    info = run_episode(LawnmowerPlanner(np.random.default_rng(0)), env)
    assert info["steps"] == 399
    assert info["energy_spent"] == pytest.approx(399 * 1.6)
    assert info["coverage"] == pytest.approx(400 / 1024)


def test_the_budget_is_never_overdrawn_and_a_finished_episode_refuses_steps():
    """T-E4."""
    from scoutfield.planners.baselines import RandomPlanner

    for seed in range(5):
        env = make_env(seed=seed, budget=150.0)
        run_episode(RandomPlanner(np.random.default_rng(seed)), env)
        assert env.energy_spent <= env.budget
        e = _energy()
        assert is_exhausted(env.budget - env.energy_spent, e["hover"], e["translate"])
        with pytest.raises(RuntimeError):
            env.step(0)


def test_coverage_ceiling_is_in_the_intended_regime():
    """T-E5: the 32x32 config caps reachable coverage near 40%."""
    from scoutfield.config import load_config
    from scoutfield.envs.field_env import coverage_ceiling

    env = load_config("configs/ppo_field32.yaml").section("env")
    ceiling = coverage_ceiling(env["grid"], env["budget"],
                               env["energy"]["hover"], env["energy"]["translate"])
    assert 0.30 <= ceiling <= 0.55, (
        f"coverage ceiling {ceiling:.3f} is outside the intended regime; "
        "retune env.budget in configs/ppo_field32.yaml"
    )
