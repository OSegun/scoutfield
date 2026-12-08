"""
Stage 09: sensitivity of the planner comparison to the energy model.

    python experiments/09_energy_sensitivity.py --config configs/sweep.yaml

What runs
---------
Every condition under ``energy_sensitivity`` in ``configs/sweep.yaml``, each on its own,
with everything else as in stage 04: the PlantDoc ``shift_eval`` pool, the shift-fitted
reference temperature, tau, the temperature grid, the evaluation seeds and the fields.

* ``return_reserve``: the episode ends while a straight flight back to the start cell is
  still affordable, and that flight is charged (``ReturnFlightReserve``).
* ``look_dominated``, ``equal``, ``flight_dominated``: the price of a cell of flight
  against a look is changed, and the budget is scaled so it buys the same number of
  straight steps as the default. The coverage ceiling is unchanged; only the relative
  price of looking and flying moves.

The default condition is stage 04's reference rows; it is not re-run here. A condition
enters no seed, so at a given seed every condition meets the same fields and the same
image draws as stage 04, and differences come from the condition alone.

PPO is evaluated as trained, at the default costs and without a reserve: it is told
neither, and only the environment applies them (docs/METHOD.md, "Energy conditions").

Resumable through the artefact store, stage ``09_energy``, as stages 04 and 05 are. Each
invocation runs at most ``--job-budget`` jobs, else ``$JOB_BUDGET``, else
``runner.job_budget`` in configs/sweep.yaml, as stage 04 does, so a loop of short
invocations can run it to the end:

    while JOB_BUDGET=60 python experiments/09_energy_sensitivity.py; do :; done

Exit codes: 0 while jobs remain, 1 when every job is done and the summary is written, 2
if the invocation aborted. The rows that finished before an abort are pushed, and running
again resumes from them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

from scoutfield.config import load_config
from scoutfield.utils.artifacts import get_store, load_settings
from scoutfield.utils.checkpoint import DoneRegistry
from scoutfield.utils.paths import results_dir
from scoutfield.utils.seeding import run_id, seed_everything

STAGE = "09_energy"
CSV_NAME = "energy_sensitivity.csv"
REGISTRY_NAME = "_done_energy.json"
SUMMARY_NAME = "energy_sensitivity_summary.json"


def _sweep_driver():
    """The sibling ``04_sweep.py``, loaded by path: ``experiments/`` is not a package."""
    spec = importlib.util.spec_from_file_location(
        "sweep_driver", Path(__file__).with_name("04_sweep.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def condition_settings(env_cfg: dict, overrides: dict) -> dict:
    """The energy settings one condition runs at: the default ones, then its overrides.

    Returns ``budget``, ``hover``, ``translate`` and ``return_reserve`` (as 0 or 1, so the
    CSV column stays numeric). An override naming any other setting raises, so a typo
    in the config cannot silently run the default.
    """
    energy = env_cfg["energy"]
    settings = {"budget": float(env_cfg["budget"]), "hover": float(energy["hover"]),
                "translate": float(energy["translate"]),
                "return_reserve": int(bool(energy["return_reserve"]))}
    for key, value in (overrides or {}).items():
        if key not in settings:
            raise KeyError(f"energy condition sets unknown setting {key!r}; "
                           f"have {sorted(settings)}")
        settings[key] = int(bool(value)) if key == "return_reserve" else float(value)
    return settings


def check_straight_steps(settings: dict, straight_steps: int, name: str) -> None:
    """Stop unless the condition's budget buys exactly ``straight_steps`` straight steps.

    That is what holds the coverage ceiling equal across conditions.
    """
    steps = settings["budget"] / (settings["hover"] + settings["translate"])
    if abs(steps - straight_steps) > 1e-9:
        raise ValueError(f"energy condition {name!r}: budget {settings['budget']:g} buys "
                         f"{steps:g} straight steps, not {straight_steps}; the coverage "
                         f"ceiling would differ from the default")


def build_energy_jobs(cfg, env_cfg: dict, agents=None, conditions=None) -> list[dict]:
    """Every stage 09 run, each with the ``run_id`` the registry keys on.

    The run id is stage 04's, plus the policy for PPO, plus ``__energy-<condition>``, so a
    run is reproducible from ``(agent, seed, T, tau, sigma, condition)`` and never shares
    an id with a stage 04 or stage 05 run.
    """
    section = cfg.section("energy_sensitivity")
    agents = agents or list(section["agents"])
    chosen = conditions or list(section["conditions"])
    tau = float(env_cfg["detect_threshold"])
    sigmas = [float(s) for s in cfg["cluster_sigmas"]]
    median_sigma = sigmas[len(sigmas) // 2]
    every_policy = [int(s) for s in cfg["ppo_train_seeds"]]
    reference_policy = [int(cfg["seed"])]
    reference = str(cfg["reference_condition"])

    jobs = []
    for name in chosen:
        spec = section["conditions"][name]
        settings = condition_settings(env_cfg, spec.get("env"))
        check_straight_steps(settings, int(section["straight_steps"]), name)
        ppo_mode = str(spec["ppo"])
        if ppo_mode not in ("every_policy", "reference_policy"):
            raise ValueError(f"energy condition {name!r}: ppo must be every_policy or "
                             f"reference_policy, got {ppo_mode!r}")
        for agent in agents:
            if agent == "ppo":
                policies = every_policy if ppo_mode == "every_policy" else reference_policy
                agent_sigmas = sigmas if ppo_mode == "every_policy" else [median_sigma]
            else:
                policies, agent_sigmas = [None], sigmas
            for temperature in cfg["temperatures"]:
                for seed in cfg["seeds"]:
                    for sigma in agent_sigmas:
                        for policy in policies:
                            suffix = "" if policy is None else f"-p{policy}"
                            jobs.append({
                                "run_id": run_id(agent, seed, temperature, tau, sigma)
                                + suffix + f"__energy-{name}",
                                "agent": agent,
                                "seed": int(seed),
                                "temperature": float(temperature),
                                "tau": tau,
                                "sigma": sigma,
                                "ppo_train_seed": policy,
                                "reference_condition": reference,
                                "energy_condition": name,
                                **settings,
                            })
    return jobs


def run_energy_sweep(cfg, agents=None, conditions=None, job_budget: int | None = None,
                     store=None) -> tuple[Path, list[dict]]:
    """Run pending stage 09 jobs, resumable through the artefact store."""
    sweep = _sweep_driver()
    store = store or get_store()
    env_cfg = load_config("configs/ppo_field32.yaml").section("env")
    push_every = int(load_settings()["push_every_jobs"])
    csv_path = results_dir() / CSV_NAME
    registry_path = results_dir() / REGISTRY_NAME
    sweep.sync_resume_state(store, STAGE, registry_path, csv_path)
    registry = DoneRegistry(registry_path)
    store.record_inputs(STAGE, [("02_calibration", "calibration_sweep.json")])

    jobs = build_energy_jobs(cfg, env_cfg, agents, conditions)
    pending = [j for j in jobs if j["run_id"] not in registry]
    todo = pending[:job_budget or len(pending)]
    print(f"{len(jobs) - len(pending)}/{len(jobs)} energy jobs done; running {len(todo)}")

    try:
        for i, job in enumerate(todo, start=1):
            row = sweep.run_job(job, cfg, store=store)
            if row["ece"] is None:
                raise RuntimeError(f"{job['run_id']}: no ECE for this condition; check "
                                   f"stage 02 of run {store.run_id}")
            sweep._append_row(csv_path, row)
            registry.mark(job["run_id"])
            print(f"  {job['energy_condition']:<17} T={job['temperature']:.2f} "
                  f"{job['agent']:<14} det/E {row['detections_per_joule']:.4f}  "
                  f"return {row['return_energy']:.2f}")
            if i % push_every == 0:
                sweep.push_state(store, STAGE, [csv_path, registry_path],
                                 f"{i} energy jobs")
    finally:
        sweep.push_state(store, STAGE, [csv_path, registry_path], "end of invocation")
    return csv_path, jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sweep.yaml")
    parser.add_argument("--agents", nargs="*", default=None,
                        help="restrict to these planners; PPO is expensive")
    parser.add_argument("--conditions", nargs="*", default=None,
                        help="restrict to these energy conditions")
    parser.add_argument("--job-budget", type=int, default=None,
                        help="stop after N jobs; overrides config and $JOB_BUDGET")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    budget = args.job_budget or int(os.environ.get("JOB_BUDGET",
                                                   cfg.section("runner")["job_budget"]))
    store = get_store()
    csv_path, jobs = run_energy_sweep(cfg, args.agents, args.conditions, budget, store)

    registry = DoneRegistry(results_dir() / REGISTRY_NAME)
    remaining = [j for j in jobs if j["run_id"] not in registry]
    if remaining:
        print(f"{len(remaining)} energy jobs remain; run again to continue")
        raise SystemExit(0)

    from scoutfield.analysis.summary import build_energy_summary

    summary = build_energy_summary(csv_path, cfg)
    summary["run_id"] = store.run_id
    out = results_dir() / SUMMARY_NAME
    with out.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    store.push(STAGE, [csv_path, results_dir() / REGISTRY_NAME, out],
               "energy sweep complete")
    print(f"wrote and pushed {out} from {len(jobs)} jobs")
    print(f"ENERGY SWEEP COMPLETE: {len(jobs)} jobs")
    raise SystemExit(1)


def cli() -> None:
    """Run ``main`` and turn any failure into exit code 2.

    An uncaught exception would otherwise exit 1, the code for a finished stage, and a
    loop that runs the stage until it exits non-zero would take a crash for the end.
    """
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:
        import traceback

        traceback.print_exc()
        print(f"\nENERGY SWEEP ABORTED, jobs remain: {type(exc).__name__}: {exc}\n"
              f"The finished rows and the done-registry were pushed to the store, so "
              f"fixing the cause and re-running resumes from there.")
        raise SystemExit(2) from exc


if __name__ == "__main__":
    cli()
