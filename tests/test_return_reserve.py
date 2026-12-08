"""
The return reserve, the route measures and the energy conditions of stage 09.

Each test checks one rule of docs/METHOD.md, section "3. Environment": subsections
"Return reserve", "Route measures" and "Energy conditions".
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from scoutfield.config import Config, load_config
from scoutfield.envs.energy import MOVES, ReturnFlightReserve, dearest_move_cost, is_exhausted
from tests.test_field_env import (
    SYNTHETIC_PI_CAL,
    ScriptedClassifier,
    make_env,
    run_episode,
    synthetic_classifier,
)

ROOT = Path(__file__).resolve().parents[1]
_ACTION = {move: i for i, move in enumerate(MOVES)}


def _driver(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""),
                                                  ROOT / "experiments" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _planners(seed: int) -> dict:
    from scoutfield.planners.baselines import (
        GreedyEntropyPlanner,
        LawnmowerPlanner,
        RandomPlanner,
    )
    from scoutfield.planners.oracle import OraclePlanner

    return {"lawnmower": LawnmowerPlanner(np.random.default_rng(seed)),
            "greedy_entropy": GreedyEntropyPlanner(np.random.default_rng(seed), 0.05),
            "random": RandomPlanner(np.random.default_rng(seed)),
            "oracle": OraclePlanner()}


def _cfg():
    return load_config(ROOT / "configs" / "sweep.yaml")


def _env_cfg():
    return load_config(ROOT / "configs" / "ppo_field32.yaml").section("env")


# ---------------------------------------------------------------- the rule

def test_the_reserve_is_off_in_the_default_configuration():
    assert _env_cfg()["energy"]["return_reserve"] is False
    env = make_env(seed=0)
    assert env.reserve is None


@pytest.mark.parametrize("name", ["lawnmower", "greedy_entropy", "random", "oracle"])
def test_the_reserve_is_never_violated(name):
    """After every step the energy left covers the straight flight home."""
    for seed in range(3):
        env = make_env(seed=seed, budget=200.0, return_reserve=True)
        planner = _planners(seed)[name]
        obs = env.reset()
        planner.reset(env)
        done = False
        while not done:
            obs, _, done, info = env.step(planner.act(obs, env))
            scouting_left = env.budget - info["scouting_energy"]
            assert scouting_left >= env.reserve.return_cost(env.pos) - 1e-9
        assert env.energy_spent <= env.budget + 1e-9


@pytest.mark.parametrize("name", ["lawnmower", "greedy_entropy", "random", "oracle"])
def test_the_return_is_charged(name):
    env = make_env(seed=1, budget=200.0, return_reserve=True)
    info = run_episode(_planners(1)[name], env)
    d = math.hypot(env.pos[0] - env.start[0], env.pos[1] - env.start[1])
    assert info["return_energy"] == pytest.approx(env.e_translate * d)
    assert info["energy_spent"] == pytest.approx(info["scouting_energy"]
                                                 + info["return_energy"])
    assert info["detections_per_joule"] == pytest.approx(info["detections"]
                                                         / info["energy_spent"])


def test_the_reserve_ends_the_episode_before_the_plain_rule():
    """The reserve rule fires no later than the dearest-move rule, at any position."""
    reserve = ReturnFlightReserve((16, 16), 1.0, 0.6)
    for remaining in np.linspace(0.0, 40.0, 81):
        for pos in [(16, 16), (0, 0), (31, 5), (20, 20)]:
            if is_exhausted(remaining, 1.0, 0.6):
                assert reserve.must_return(remaining, pos)


def test_the_literal_rule_would_break_the_reserve_and_this_rule_does_not():
    """Energy for 'return plus dearest move' alone is short after a diagonal away.

    With just over ``return + dearest`` left, a diagonal away from home pays the dearest
    move and adds sqrt(2) cells to the flight home, so the reserve would be short by up
    to ``translate * sqrt(2)``. The rule in use ends the episode at that state.
    """
    hover, translate = 1.0, 0.6
    reserve = ReturnFlightReserve((16, 16), hover, translate)
    pos = (20, 20)
    remaining = reserve.return_cost(pos) + dearest_move_cost(hover, translate) + 0.01
    after = remaining - dearest_move_cost(hover, translate)
    away = (21, 21)
    assert after < reserve.return_cost(away)            # the literal rule fails here
    assert reserve.must_return(remaining, pos)          # this rule stops first


def test_no_move_from_a_permitted_state_breaks_the_reserve():
    """Wherever the rule lets the drone continue, every move keeps the reserve."""
    hover, translate = 1.0, 0.6
    reserve = ReturnFlightReserve((16, 16), hover, translate)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        pos = (int(rng.integers(0, 32)), int(rng.integers(0, 32)))
        remaining = float(rng.uniform(0.0, 30.0))
        if reserve.must_return(remaining, pos):
            continue
        for dr, dc in MOVES:
            cost = hover + translate * math.hypot(dr, dc)
            assert remaining - cost >= reserve.return_cost((pos[0] + dr, pos[1] + dc))


def test_the_last_reward_charges_the_flight_home():
    """On the step that ends the episode, mu charges the step and the flight home."""
    env = make_env(seed=0, grid=6, budget=12.0, return_reserve=True,
                   classifier=ScriptedClassifier([0.5] * 50))
    env.field.labels = np.zeros((6, 6), dtype=np.int8)
    env.reset()
    east = _ACTION[(0, 1)]
    done, reward = False, 0.0
    while not done:
        before = env.energy_spent
        _, reward, done, info = env.step(east if env.pos[1] < 5 else _ACTION[(1, 0)])
    step = info["scouting_energy"] - before   # the last step's own cost
    assert info["return_energy"] > 0
    # A report of p = pi_cal = 0.5 moves no belief: the reward is the energy term alone.
    assert reward == pytest.approx(-env.mu * (step + info["return_energy"]))


# ------------------------------------------------------------- route measures

def test_route_measures_on_a_hand_built_episode():
    """Refused move, two straight moves, one diagonal, and a return to a seen cell.

    From (0, 0): N is refused (look again at (0, 0)); E to (0, 1); SE to (1, 2); W to
    (1, 1); N to (0, 1), already seen. Six looks: four distinct cells, two revisits.
    Cells flown: 1 + sqrt(2) + 1 + 1.
    """
    env = make_env(seed=0, grid=6, start=(0, 0),
                   classifier=ScriptedClassifier([0.5] * 6))
    env.field.labels = np.zeros((6, 6), dtype=np.int8)
    env.reset()
    for move in [(-1, 0), (0, 1), (1, 1), (0, -1), (-1, 0)]:
        _, _, _, info = env.step(_ACTION[move])
    assert info["distinct_cells"] == 4
    assert info["revisits"] == 2
    assert info["path_length"] == pytest.approx(3 + math.sqrt(2))
    assert info["return_energy"] == 0.0
    assert info["scouting_energy"] == info["energy_spent"]
    assert info["distinct_cells"] + info["revisits"] == env.steps + 1


def test_the_flight_home_is_not_part_of_the_path():
    env = make_env(seed=2, budget=150.0, return_reserve=True)
    info = run_episode(_planners(2)["lawnmower"], env)
    assert info["return_energy"] > 0
    straight = info["path_length"]
    assert info["scouting_energy"] == pytest.approx(env.steps * env.e_hover
                                                    + env.e_translate * straight)


# ------------------------------------------------------- energy conditions

def test_every_condition_buys_the_same_straight_steps():
    energy = _driver("09_energy_sensitivity.py")
    cfg, env_cfg = _cfg(), _env_cfg()
    section = cfg.section("energy_sensitivity")
    for name, spec in section["conditions"].items():
        s = energy.condition_settings(env_cfg, spec.get("env"))
        assert s["budget"] / (s["hover"] + s["translate"]) == pytest.approx(
            section["straight_steps"]), name


def test_a_condition_with_the_wrong_budget_is_refused():
    energy = _driver("09_energy_sensitivity.py")
    s = energy.condition_settings(_env_cfg(), {"translate": 2.0})   # budget left at 640
    with pytest.raises(ValueError, match="straight steps"):
        energy.check_straight_steps(s, 400, "broken")
    with pytest.raises(KeyError):
        energy.condition_settings(_env_cfg(), {"translte": 2.0})


@pytest.mark.parametrize("translate,budget", [(0.2, 480.0), (1.0, 800.0), (2.0, 1200.0)])
def test_a_lawnmower_reaches_the_same_coverage_ceiling_at_every_cost(translate, budget):
    from scoutfield.planners.baselines import LawnmowerPlanner

    env = make_env(seed=0, e_translate=translate, budget=budget)
    info = run_episode(LawnmowerPlanner(np.random.default_rng(0)), env)
    assert info["steps"] == 399
    assert info["coverage"] == pytest.approx(400 / 1024)


def test_energy_job_counts_and_ids():
    energy = _driver("09_energy_sensitivity.py")
    sweep = _driver("04_sweep.py")
    tau = _driver("05_tau_sensitivity.py")
    cfg, env_cfg = _cfg(), _env_cfg()
    jobs = energy.build_energy_jobs(cfg, env_cfg)
    by = {}
    for j in jobs:
        by.setdefault(j["energy_condition"], []).append(j)
    assert len(by["return_reserve"]) == 360 + 270
    for name in ("look_dominated", "equal", "flight_dominated"):
        assert len(by[name]) == 360 + 30
        ppo = [j for j in by[name] if j["agent"] == "ppo"]
        assert {j["ppo_train_seed"] for j in ppo} == {int(cfg["seed"])}
        assert {j["sigma"] for j in ppo} == {1.5}
    ids = [j["run_id"] for j in jobs]
    assert len(ids) == len(set(ids))
    others = {j["run_id"] for j in sweep.build_job_list(cfg)} \
        | {j["run_id"] for j in tau.build_tau_jobs(cfg)}
    assert not others & set(ids)


def _small_cfg():
    cfg = _cfg()
    return Config(data={**cfg.data, "eval_episodes": 2}, path=cfg.path)


def test_results_reproduce_from_agent_seed_t_tau_sigma_and_condition():
    energy = _driver("09_energy_sensitivity.py")
    sweep = _driver("04_sweep.py")
    cfg = _small_cfg()
    jobs = [j for j in energy.build_energy_jobs(cfg, _env_cfg(), agents=["greedy_entropy"])
            if j["seed"] == 1 and j["temperature"] == 1.0 and j["sigma"] == 1.5]
    by_condition = {j["energy_condition"]: j for j in jobs}

    def row(job):
        return sweep.run_job(job, cfg, classifier=synthetic_classifier(job["seed"]),
                             calibration_prevalence=SYNTHETIC_PI_CAL)

    first = row(by_condition["return_reserve"])
    again = row(by_condition["return_reserve"])
    assert first.keys() == again.keys()
    for key in first:   # NaN (an undefined metric) is equal to itself here
        a, b = first[key], again[key]
        assert a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b)), key
    assert first["return_energy"] > 0
    other = row(by_condition["flight_dominated"])
    assert other["run_id"] != first["run_id"]
    assert other["translate"] == 2.0 and other["budget"] == 1200.0
    assert other["return_energy"] == 0.0


def test_a_condition_enters_no_seed():
    """At one seed every condition meets the same field."""
    default = make_env(seed=3)
    reserve = make_env(seed=3, return_reserve=True)
    costly = make_env(seed=3, e_translate=2.0, budget=1200.0)
    for env in (default, reserve, costly):
        env.reset()
    assert np.array_equal(default.field.labels, reserve.field.labels)
    assert np.array_equal(default.field.labels, costly.field.labels)


def test_an_abort_exits_2_not_the_finished_code(monkeypatch):
    """A crash must not look like a finished stage to a loop that stops on non-zero."""
    energy = _driver("09_energy_sensitivity.py")

    def broken():
        raise RuntimeError("store unreachable")

    monkeypatch.setattr(energy, "main", broken)
    with pytest.raises(SystemExit) as stop:
        energy.cli()
    assert stop.value.code == 2
