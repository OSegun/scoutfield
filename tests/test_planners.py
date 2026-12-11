"""
Planner contract tests.

Every planner, the three hand-written baselines, the oracle and PPO, goes through one
evaluation path, so they must all satisfy one interface: ``act(obs, env) -> int``
with an optional ``reset(env)``. A planner that needs special handling in the
sweep is a planner that is not being compared on equal terms.

The PPO test trains for a few hundred steps. That is not convergence and is not
meant to be: it checks that the training path runs, checkpoints and resumes, which
is the part that breaks silently.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_field_env import make_env as make_field_env


def _synthetic_classifier(seed: int = 0):
    from scoutfield.perception.adapter import CNNClassifier

    rng = np.random.default_rng(seed)
    pool = {0: rng.normal(-0.9, 1.0, 4000), 1: rng.normal(0.9, 1.0, 4000)}
    return CNNClassifier(logit_pool=pool, temperature=1.0, rng=rng)


def _run(agent, env) -> dict:
    obs = env.reset()
    if hasattr(agent, "reset"):
        agent.reset(env)
    done = False
    info: dict = {}
    while not done:
        action = agent.act(obs, env)
        assert isinstance(action, (int, np.integer)), type(action)
        assert 0 <= int(action) < env.n_actions, action
        obs, _, done, info = env.step(int(action))
    return info


@pytest.mark.parametrize("name", ["lawnmower", "random", "greedy_entropy", "oracle"])
def test_every_planner_satisfies_the_agent_contract(name):
    """One interface for all planners, learned or not."""
    from scoutfield.config import load_config
    from scoutfield.planners import OraclePlanner, make_baseline

    rng = np.random.default_rng(0)
    settings = load_config("configs/sweep.yaml").section("planners")
    agent = OraclePlanner() if name == "oracle" else make_baseline(name, rng, settings)

    info = _run(agent, make_field_env(seed=0, budget=120.0))
    for key in ("recall", "precision", "detections_per_joule",
                "false_alarms", "coverage", "time_to_first_detection"):
        assert key in info


def test_oracle_bounds_the_lawnmower_on_detections_per_joule():
    """The oracle is a reference, not a competitor.

    A baseline beating it would mean the oracle is not seeing ground truth, or is
    paying different energy; either way the regret it defines would be wrong.
    """
    from scoutfield.planners import LawnmowerPlanner, OraclePlanner

    oracle = _run(OraclePlanner(), make_field_env(seed=0, budget=240.0))
    lawn = _run(LawnmowerPlanner(np.random.default_rng(0)),
                make_field_env(seed=0, budget=240.0))
    assert oracle["detections_per_joule"] >= lawn["detections_per_joule"]


def test_lawnmower_sweeps_in_boustrophedon_order_without_revisits():
    """T-P1: from the start cell it walks to the nearest waypoint, then follows the sweep."""
    from scoutfield.planners import LawnmowerPlanner
    from scoutfield.planners.baselines import boustrophedon_waypoints

    wp = boustrophedon_waypoints(4)
    assert wp[:8] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (1, 1), (1, 0)]

    env = make_field_env(seed=0, start=[0, 0])
    env.reset()
    planner = LawnmowerPlanner(np.random.default_rng(0))
    planner.reset(env)
    path = [env.pos]
    for _ in range(2 * env.n - 1):
        env.step(planner.act(None, env))
        path.append(env.pos)
    assert path == boustrophedon_waypoints(env.n)[:2 * env.n]
    assert len(set(path)) == len(path)


def test_lawnmower_from_the_centre_never_revisits_before_the_budget_ends():
    from scoutfield.planners import LawnmowerPlanner

    env = make_field_env(seed=0)
    info = _run(LawnmowerPlanner(np.random.default_rng(0)), env)
    assert int((env.visits > 0).sum()) == info["steps"] + 1  # every step a new cell


def test_random_planner_is_seeded_and_uniform():
    """T-P2: same seed, same actions; each of the eight within 1% of 1/8."""
    from scoutfield.planners import RandomPlanner

    env = make_field_env(seed=0)
    env.reset()
    p1, p2 = RandomPlanner(np.random.default_rng(4)), RandomPlanner(np.random.default_rng(4))
    s1 = [p1.act(None, env) for _ in range(10000)]
    s2 = [p2.act(None, env) for _ in range(10000)]
    assert s1 == s2
    freq = np.bincount(s1, minlength=8) / len(s1)
    assert np.all(np.abs(freq - 1 / 8) < 0.01), freq


def test_greedy_entropy_picks_the_best_scoring_neighbour():
    """T-P3: the most uncertain on-grid neighbour, net of the visit penalty; ties at random."""
    from scoutfield.planners import GreedyEntropyPlanner

    env = make_field_env(seed=0)
    env.reset()
    r, c = env.pos
    env.belief[:, :] = 0.05
    env.visits[:, :] = 0
    env.belief[r, c + 1] = 0.5          # east: entropy 1 bit
    env.belief[r + 1, c] = 0.5          # south: also 1 bit, but visited twice
    env.visits[r + 1, c] = 2
    planner = GreedyEntropyPlanner(np.random.default_rng(0), visit_penalty=0.05)
    assert planner.act(None, env) == 2  # E

    env.visits[r + 1, c] = 0            # now a tie between E and S
    picks = {GreedyEntropyPlanner(np.random.default_rng(s), 0.05).act(None, env)
             for s in range(50)}
    assert picks == {2, 4}


def test_greedy_entropy_never_leaves_the_grid():
    from scoutfield.envs.energy import MOVES
    from scoutfield.planners import GreedyEntropyPlanner

    env = make_field_env(seed=0, start=[0, 0])
    env.reset()
    env.belief[:, :] = 0.05
    planner = GreedyEntropyPlanner(np.random.default_rng(0), 0.05)
    for _ in range(50):
        a = planner.act(None, env)
        dr, dc = MOVES[a]
        assert 0 <= env.pos[0] + dr < env.n and 0 <= env.pos[1] + dc < env.n


def test_regret_is_zero_when_matching_the_oracle():
    from scoutfield.planners.oracle import regret

    assert regret(0.5, 0.5) == 0.0
    assert regret(0.25, 0.5) == pytest.approx(0.5)
    # The oracle is a greedy lower bound, so a planner can beat it; regret is then
    # negative and must not be clipped to 0.
    assert regret(0.75, 0.5) == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        regret(0.5, 0.0)


def test_ppo_trains_checkpoints_and_resumes(tmp_path, monkeypatch, store):
    """The training path runs, pushes its state to the store, and resumes from it.

    Kaggle kills sessions, so a training loop that cannot resume is a bug. This is
    the cheapest version of that check: a few hundred steps, not convergence.
    """
    from scoutfield.config import load_config
    from scoutfield.planners.ppo import PPOPlanner, train_ppo

    # Redirected so a test cannot overwrite a real run's local checkpoint.
    monkeypatch.setattr("scoutfield.utils.paths.checkpoints_dir",
                        lambda *p: _mk(tmp_path, "checkpoints", *p))
    monkeypatch.setattr("scoutfield.utils.paths.results_dir",
                        lambda: _mk(tmp_path, "results"))

    cfg = load_config("configs/ppo_field32.yaml")
    cfg.data["ppo"].update({"n_envs": 1, "n_steps": 128, "batch_size": 64,
                            "checkpoint_freq": 128})
    clf = _synthetic_classifier()

    pi_cal = 0.5  # the synthetic pool's diseased share
    with pytest.raises(ValueError, match="calibration_prevalence"):
        train_ppo(cfg, seed=0, classifier=clf, total_timesteps=256, store=store)
    first = train_ppo(cfg, seed=0, classifier=clf, total_timesteps=256, store=store,
                      calibration_prevalence=pi_cal)
    assert first.exists()
    for name in ("ppo_seed0.zip", "ppo_seed0_resume.zip", "ppo_curve_seed0.json"):
        assert store.has("03_ppo", name), f"{name} was not pushed"
    curve = store.pull_json("03_ppo", "ppo_curve_seed0.json")
    assert curve["complete"] is True and curve["total_timesteps"] == 256
    assert curve["effective_divisor"] == curve["reference_temperature"]
    assert curve["calibration_prevalence"] == pi_cal

    # A finished seed is skipped, not retrained.
    again = train_ppo(cfg, seed=0, classifier=clf, total_timesteps=256, store=store,
                      calibration_prevalence=pi_cal)
    assert again.read_bytes() == store.pull("03_ppo", "ppo_seed0.zip").read_bytes()

    # A longer run of the same seed resumes from the stored state.
    longer = train_ppo(cfg, seed=0, classifier=clf, total_timesteps=384, store=store,
                       calibration_prevalence=pi_cal)
    curve = store.pull_json("03_ppo", "ppo_curve_seed0.json")
    assert curve["resumed_from_timestep"] == 256
    assert curve["total_timesteps"] == 384

    planner = PPOPlanner(longer)
    info = _run(planner, make_field_env(seed=1, budget=120.0))
    assert 0.0 <= info["coverage"] <= 1.0


def _mk(root, *parts):
    p = root.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
