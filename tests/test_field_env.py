"""
The scouting environment: state, observation, reward, metrics and the Gymnasium wrapper.

Every planner runs in this one environment and sees this one observation, so a fault
here moves every result at once. Each test checks one rule of docs/METHOD.md,
section "3. Environment".
"""

from __future__ import annotations

import numpy as np
import pytest

#: Diseased share of the synthetic pool below (2000 logits per class): its calibration
#: prevalence, the divisor of the belief update in these tests.
SYNTHETIC_PI_CAL = 0.5


def synthetic_classifier(seed: int = 0, mu: float = 0.9):
    """The classifier adapter fed a synthetic logit pool rather than a trained network.

    These tests are about the environment; requiring a trained model would keep them
    out of CI.
    """
    from scoutfield.perception.adapter import CNNClassifier

    rng = np.random.default_rng(seed)
    pool = {0: rng.normal(-mu, 1.0, 2000), 1: rng.normal(mu, 1.0, 2000)}
    return CNNClassifier(logit_pool=pool, temperature=1.0, rng=rng)


def make_env(seed: int = 0, grid: int | None = None, budget: float | None = None,
             classifier=None, **overrides):
    """A ``FieldScoutEnv`` built by the shared factory from configs/ppo_field32.yaml."""
    from scoutfield.config import load_config
    from scoutfield.envs.field_env import make_field_env

    cfg = load_config("configs/ppo_field32.yaml")
    if grid is not None:
        cfg.data["env"]["grid"] = grid
    if budget is not None:
        overrides["budget"] = budget
    overrides.setdefault("calibration_prevalence", SYNTHETIC_PI_CAL)
    return make_field_env(cfg, seed=seed, classifier=classifier or synthetic_classifier(seed),
                          **overrides)


def run_episode(planner, env) -> dict:
    obs = env.reset()
    planner.reset(env)
    done, info = False, {}
    while not done:
        obs, _, done, info = env.step(planner.act(obs, env))
    return info


class ScriptedClassifier:
    """Reports a fixed sequence of probabilities, ignoring the true label."""

    def __init__(self, reports):
        self.reports = list(reports)
        self.T = 1.0

    def set_temperature(self, temperature):
        self.T = float(temperature)

    def observe(self, true_label):
        p = self.reports.pop(0)
        return float(p), int(p > 0.5)


def _scripted_env(reports, labels, **overrides):
    """A 6x6 field with hand-set labels and a scripted classifier."""
    env = make_env(seed=0, grid=6, classifier=ScriptedClassifier(reports), **overrides)
    env.field.labels = np.asarray(labels, dtype=np.int8)
    env.reset()
    return env


# ------------------------------------------------------------------ reset

def test_reset_starts_at_the_centre_and_looks_once_for_free():
    env = make_env(seed=0)
    obs = env.reset()
    assert env.pos == (16, 16)
    assert env.energy_spent == 0.0 and env.steps == 0
    assert env.visits.sum() == 1 and env.visits[16, 16] == 1
    assert len(obs) == env.obs_dim


def test_each_later_reset_draws_a_new_field():
    env = make_env(seed=0)
    env.reset()
    first = env.field.labels.copy()
    env.reset()
    assert not np.array_equal(first, env.field.labels)


def test_observation_dimension():
    """T-V1: 78 local values plus an 8x8 belief map and an 8x8 position map."""
    env = make_env()
    assert len(env.reset()) == env.obs_dim == 78 + 128
    without = make_env(include_global_map=False)
    assert len(without.reset()) == without.obs_dim == 78


def test_local_observation_layout():
    """T-V2: channel-major belief, entropy (bits), v / (1 + v); off-grid 0; three scalars."""
    from scoutfield.envs.belief import binary_entropy

    env = make_env(include_global_map=False)
    env.reset()
    env.pos = (0, 1)  # top edge: the patch's first two rows and first column are off the grid
    env.belief[:] = 0.4
    env.visits[:] = 0
    env.visits[0, 1] = 3
    env.energy_spent = 160.0
    obs = env._obs()
    patch = obs[:75].reshape(3, 5, 5)

    assert np.all(patch[:, :2, :] == 0.0) and np.all(patch[:, :, 0] == 0.0)
    assert patch[0, 2, 2] == pytest.approx(0.4)
    assert patch[1, 2, 2] == pytest.approx(binary_entropy(0.4))
    assert patch[2, 2, 2] == pytest.approx(3 / 4)
    assert patch[2, 2, 3] == 0.0
    assert obs[75:] == pytest.approx([(640 - 160) / 640, 0.0, 1 / 31])


def test_coarse_belief_is_mean_pooled_and_prior_padded():
    """T-V3: padding uses the prior, not zero, which would mean "certainly healthy"."""
    env = make_env(grid=30)  # 30 does not divide by 8, so the padding path is used
    env.reset()
    env.belief[:, :] = 0.5
    coarse = env._coarse_belief()
    assert coarse.shape == (8, 8)
    assert np.isclose(coarse[0, 0], 0.5)
    assert env.prior < coarse[-1, -1] < 0.5


def test_a_move_off_the_grid_keeps_position_and_charges_only_the_look():
    """T-V4."""
    env = make_env(start=[0, 0])
    env.reset()
    _, _, _, info = env.step(0)  # north, off the grid
    assert env.pos == (0, 0)
    assert info["energy_spent"] == pytest.approx(1.0)
    assert env.visits[0, 0] == 2  # a fresh look at the same cell
    env.step(3)  # south-east, a diagonal
    assert env.pos == (1, 1)
    assert env.energy_spent == pytest.approx(1.0 + 1.0 + 0.6 * 2 ** 0.5)


def test_reward_is_entropy_drop_plus_detections_minus_energy():
    """T-V5: alpha * (bits of map entropy removed) + lam * new true calls - mu * cost."""
    from scoutfield.envs.belief import binary_entropy, update_belief

    labels = np.zeros((6, 6))
    labels[3, 4] = 1  # east of the centre (3, 3) is (3, 4)
    # The opening look reports pi_cal, so it carries no evidence.
    env = _scripted_env([SYNTHETIC_PI_CAL, 0.99, 0.2], labels)
    total_before = binary_entropy(env.belief).sum()
    _, reward, _, _ = env.step(2)  # east, onto the diseased cell, report 0.99
    b = update_belief(0.15, 0.99, SYNTHETIC_PI_CAL, 1e-6)
    assert b >= 0.75  # a true call
    drop = total_before - binary_entropy(env.belief).sum()
    assert drop == pytest.approx(binary_entropy(0.15) - binary_entropy(b))
    assert reward == pytest.approx(1.0 * drop + 6.0 * 1 - 0.15 * 1.6)
    assert env.detected == {(3, 4)}

    _, reward, _, _ = env.step(4)  # south, healthy cell, report 0.2
    b = update_belief(0.15, 0.2, SYNTHETIC_PI_CAL, 1e-6)
    assert reward == pytest.approx(binary_entropy(0.15) - binary_entropy(b) - 0.15 * 1.6)


def test_info_metrics_on_a_scripted_episode():
    """T-V6: recall over every diseased cell; precision of calls; false alarms apart."""
    labels = np.zeros((6, 6))
    labels[3, 4] = labels[0, 0] = 1  # two diseased cells, one ever visited
    env = _scripted_env([0.1, 0.95, 0.95, 0.5], labels)
    env.step(2)  # (3, 4) diseased, called: true positive
    env.step(2)  # (3, 5) healthy, called: false alarm
    _, _, _, info = env.step(4)  # (4, 5), report 0.5
    assert info["recall"] == pytest.approx(1 / 2)
    assert info["precision"] == pytest.approx(1 / 2) and info["precision_defined"]
    assert info["false_alarms"] == 1
    assert env.false_alarm_cells == {(3, 5)}
    assert info["coverage"] == pytest.approx(4 / 36)
    assert info["time_to_first_detection"] == 1.0
    assert info["detections_per_joule"] == pytest.approx(1 / (3 * 1.6))
    for key in ("recall", "precision", "detections_per_joule", "false_alarms", "coverage",
                "time_to_first_detection", "energy_spent"):
        assert key in info


def test_calls_are_permanent_and_cells_are_called_once():
    labels = np.zeros((6, 6))
    labels[3, 4] = 1
    env = _scripted_env([0.1, 0.95, 0.01, 0.95], labels)
    env.step(2)        # called
    env.step(6)        # back west
    env.step(2)        # revisit: report 0.95 again, already called
    assert env.detected == {(3, 4)}
    assert env.info()["false_alarms"] == 0


def test_undefined_metrics():
    """No calls: precision 0 and flagged. No disease: recall NaN. No detection: NaN time."""
    env = _scripted_env([0.1, 0.1], np.zeros((6, 6)))
    _, _, _, info = env.step(2)
    assert info["precision"] == 0.0 and not info["precision_defined"]
    assert np.isnan(info["recall"])
    assert np.isnan(info["time_to_first_detection"])


def test_energy_constants_are_read_from_the_config():
    """T-V7: a different translate cost changes what a step costs."""
    env = make_env(e_translate=0.3)
    env.reset()
    env.step(4)
    assert env.energy_spent == pytest.approx(1.3)


def test_steps_are_reproducible_from_the_seed():
    """A run is reproducible from its seeds: same field, same draws, same route."""
    from scoutfield.planners.baselines import RandomPlanner

    a = run_episode(RandomPlanner(np.random.default_rng(1)), make_env(seed=7))
    b = run_episode(RandomPlanner(np.random.default_rng(1)), make_env(seed=7))
    assert a.keys() == b.keys()
    for k in a:
        assert (a[k] == b[k]) or (np.isnan(a[k]) and np.isnan(b[k])), k


def test_invalid_action_and_start_are_refused():
    env = make_env()
    env.reset()
    with pytest.raises(ValueError):
        env.step(8)
    with pytest.raises(ValueError):
        make_env(start=[40, 0])


# ------------------------------------------------------------- Gymnasium

def test_gym_wrapper_reports_termination_not_truncation():
    """T-V8: running out of energy is a terminal state, never a truncation."""
    from scoutfield.envs.gym_wrapper import GymScoutEnv

    env = GymScoutEnv(lambda seed=0: make_env(seed or 0, budget=60.0))
    env.reset(seed=0)
    terminated = truncated = False
    for _ in range(10000):
        _, _, terminated, truncated, _ = env.step(0)
        if terminated or truncated:
            break
    assert terminated and not truncated


def test_gym_wrapper_obs_matches_declared_space():
    from scoutfield.envs.gym_wrapper import GymScoutEnv

    env = GymScoutEnv(lambda seed=0: make_env(seed or 0))
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs), obs.shape
    obs, _, _, _, info = env.step(1)
    assert env.observation_space.contains(obs)
    assert "detections_per_joule" in info


def test_oracle_pays_the_same_energy_as_any_planner():
    """The oracle cheats on information, never on cost."""
    from scoutfield.envs.energy import is_exhausted
    from scoutfield.planners.oracle import OraclePlanner

    env = make_env(budget=120.0)
    info = run_episode(OraclePlanner(), env)
    assert env.energy_spent <= 120.0
    assert is_exhausted(120.0 - env.energy_spent, env.e_hover, env.e_translate)
    assert info["recall"] >= 0.0
