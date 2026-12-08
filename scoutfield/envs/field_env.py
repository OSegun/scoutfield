"""
FieldScoutEnv: a drone scouting a 32x32 field for disease under an energy budget.

What one episode is
-------------------
A field of true disease labels is drawn (``scoutfield.envs.disease_field``). The drone
starts at the start cell (the centre by default) with every cell's belief at the field
prior, and looks once at the start cell, at no cost. Each step it chooses one of eight moves
(``scoutfield.envs.energy.MOVES``), pays for the move and one look, and looks at the
cell it arrives on: the classifier reports a probability of disease for a photograph of
that cell's true class, and the cell's belief is updated (``scoutfield.envs.belief``):
the odds of the calibration prevalence, the diseased share of the split the classifier's
temperature was fitted on, are divided out of the report, and what remains is applied at
the field prior.
A revisit is a fresh look, with a new photograph drawn. When a cell's belief reaches
the threshold tau, the cell is called diseased, permanently. The episode ends as soon as
the remaining energy could no longer pay for the dearest move. With the return reserve
switched on, it ends earlier, while a straight flight back to the start cell is still
affordable, and that flight is charged (``scoutfield.envs.energy.ReturnFlightReserve``).

Only the cell under the drone is ever observed. The 5x5 patch in the observation is
what the planner is shown, not a sensor footprint.

Simulation assumption: every look at a cell draws a new, independent image of the
cell's true class from the logit pool. A real camera revisiting a cell would see much
the same scene again, so repeated looks here are more independent than they would be in
a field, and planners that revisit may look more robust than they would be.

Why this scale, and the global map
----------------------------------
At 32x32 with a budget of 640 the drone can reach at most about 39% of the cells, so a
planner has to choose where not to go; that is the regime where informative path
planning can pay for itself. A 5x5 local view cannot plan a route to a distant
high-belief region, so the observation also carries an 8x8 downsampled view of the
whole belief grid and of the drone's position on it.

Every planner, learned or hand-written, runs in this same environment, sees this same
observation and pays this same energy. No planner is advantaged through the interface.
"""

from __future__ import annotations

import numpy as np

from scoutfield.envs.belief import (
    binary_entropy,
    check_prevalence,
    is_confirmed,
    update_belief,
)
from scoutfield.envs.energy import MOVES, ReturnFlightReserve, is_exhausted, step_cost


class FieldScoutEnv:
    """The scouting environment. ``reset() -> obs``; ``step(a) -> (obs, reward, done, info)``.

    Parameters
    ----------
    field
        A ``DiseaseField``. Its first layout is used on the first ``reset``; every
        later ``reset`` draws a new layout from the field's own generator, so a
        long-lived environment (as in PPO training) meets a new field every episode.
    classifier
        Anything with ``observe(true_label) -> (probability, prediction)``.
    budget, e_hover, e_translate
        Energy per episode, cost of one look, cost per cell flown.
    prior
        The field prior: initial belief of every cell.
    calibration_prevalence
        ``pi_cal``, the diseased share of the split the classifier's temperature was
        fitted on. The update divides its odds out of every report. Required: it is
        read from the stage 02 record, never typed in.
    detect_threshold
        tau: a cell is called diseased when its belief reaches it.
    patch
        Side of the local patch in the observation (odd).
    alpha, lam, mu
        Reward weights: entropy reduction, new true detections, energy cost.
    belief_eps
        Clip applied to reported probabilities and to beliefs.
    start
        Start cell ``(row, col)``, or ``"centre"`` for ``(n // 2, n // 2)``.
    global_map_size, include_global_map
        Side of the downsampled belief and position maps appended to the
        observation, and whether to append them. With the map off, the
        observation is the 78 local values only.
    return_reserve
        Keep the energy of a straight flight back to the start cell and charge that
        flight at the end (``ReturnFlightReserve``). Off by default; off, the episode
        runs until the dearest move can no longer be paid.
    """

    n_actions: int = len(MOVES)

    def __init__(self, field, classifier, *, budget: float, prior: float,
                 calibration_prevalence: float, detect_threshold: float, patch: int, alpha: float, lam: float,
                 mu: float, e_hover: float, e_translate: float, belief_eps: float,
                 start, global_map_size: int, include_global_map: bool,
                 return_reserve: bool = False):
        self.field = field
        self.classifier = classifier
        self.n = int(field.size)
        self.budget = float(budget)
        self.prior = float(prior)
        self.calibration_prevalence = check_prevalence(calibration_prevalence)
        self.tau = float(detect_threshold)
        self.patch = int(patch)
        if self.patch < 1 or self.patch % 2 == 0:
            raise ValueError(f"patch must be a positive odd number, got {patch}")
        self.alpha, self.lam, self.mu = float(alpha), float(lam), float(mu)
        self.e_hover, self.e_translate = float(e_hover), float(e_translate)
        self.belief_eps = float(belief_eps)
        self.start = self._resolve_start(start)
        self.global_map_size = int(global_map_size)
        self.include_global_map = bool(include_global_map)
        self.reserve = (ReturnFlightReserve(self.start, self.e_hover, self.e_translate)
                        if return_reserve else None)
        self._resets = 0
        self.done = True

    # ------------------------------------------------------------------ API

    def reset(self) -> np.ndarray:
        """Start an episode: new field (after the first), prior belief, look at the start."""
        if self._resets > 0:
            self.field.redraw()
        self._resets += 1

        n = self.n
        self.belief = np.full((n, n), self.prior, dtype=float)
        self.visits = np.zeros((n, n), dtype=int)
        self.detected: set[tuple[int, int]] = set()
        self.false_alarm_cells: set[tuple[int, int]] = set()
        self.n_diseased = int(np.asarray(self.field.labels).sum())
        self.pos = self.start
        self.energy_spent = 0.0
        self.return_energy = 0.0
        self.path_length = 0.0
        self.revisits = 0
        self.steps = 0
        self.first_detection_step: int | None = None
        self.done = False
        self._look()
        return self._obs()

    def step(self, action: int):
        """Move, pay, look once, update belief, and return ``(obs, reward, done, info)``."""
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset() first")
        a = int(action)
        if not 0 <= a < self.n_actions:
            raise ValueError(f"action {action} is outside 0..{self.n_actions - 1}")

        dr, dc = MOVES[a]
        r, c = self.pos
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.n and 0 <= nc < self.n:
            distance = float(np.hypot(dr, dc))
            self.pos = (nr, nc)
        else:
            distance = 0.0  # refused: stay put, pay only the look
        cost = step_cost(distance, self.e_hover, self.e_translate)
        self.energy_spent += cost
        self.path_length += distance
        self.steps += 1

        entropy_drop, new_true = self._look()
        remaining = self.budget - self.energy_spent
        self.done = is_exhausted(remaining, self.e_hover, self.e_translate)
        if self.reserve is not None:
            self.done = self.done or self.reserve.must_return(remaining, self.pos)
            if self.done:
                # The flight home: straight, no looks, charged once at the end.
                self.return_energy = self.reserve.return_cost(self.pos)
                self.energy_spent += self.return_energy
                cost += self.return_energy
        reward = self.alpha * entropy_drop + self.lam * new_true - self.mu * cost
        return self._obs(), float(reward), self.done, self.info()

    def info(self) -> dict:
        """Episode metrics so far. Figures, analysis and the sweep read these keys.

        ``energy_spent`` includes the flight home when the return reserve is on, so
        ``detections_per_joule`` counts it; ``scouting_energy`` is the energy spent
        before it. Route metrics: ``distinct_cells`` looked at at least once,
        ``revisits`` (looks at a cell already looked at, a refused move included) and
        ``path_length`` (cells flown during scouting, diagonals as the square root of 2,
        the flight home excluded).
        """
        tp, fa = len(self.detected), len(self.false_alarm_cells)
        calls = tp + fa
        return {
            "recall": tp / self.n_diseased if self.n_diseased else float("nan"),
            "precision": tp / calls if calls else 0.0,
            "precision_defined": calls > 0,
            "detections_per_joule": tp / self.energy_spent if self.energy_spent > 0 else 0.0,
            "false_alarms": fa,
            "coverage": float((self.visits > 0).sum()) / (self.n * self.n),
            "time_to_first_detection": (float("nan") if self.first_detection_step is None
                                        else float(self.first_detection_step)),
            "energy_spent": float(self.energy_spent),
            "energy_remaining": float(self.budget - self.energy_spent),
            "steps": int(self.steps),
            "detections": tp,
            "distinct_cells": int((self.visits > 0).sum()),
            "revisits": int(self.revisits),
            "path_length": float(self.path_length),
            "return_energy": float(self.return_energy),
            "scouting_energy": float(self.energy_spent - self.return_energy),
        }

    @property
    def obs_dim(self) -> int:
        """Observation length: 3 * patch^2 + 3 local values, plus 2 * map^2 if the map is on."""
        base = 3 * self.patch * self.patch + 3
        if not self.include_global_map:
            return base
        return base + 2 * self.global_map_size * self.global_map_size

    # ------------------------------------------------------------ internals

    def _resolve_start(self, start) -> tuple[int, int]:
        if isinstance(start, str):
            if start != "centre":
                raise ValueError(f"start must be 'centre' or [row, col], got {start!r}")
            return (self.n // 2, self.n // 2)
        r, c = (int(v) for v in start)
        if not (0 <= r < self.n and 0 <= c < self.n):
            raise ValueError(f"start {start} is off the {self.n}x{self.n} grid")
        return (r, c)

    def _look(self) -> tuple[float, int]:
        """Observe the cell under the drone. Returns (entropy drop in bits, new true calls)."""
        r, c = self.pos
        label = int(self.field.labels[r, c])
        p, _ = self.classifier.observe(label)
        before = self.belief[r, c]
        if self.visits[r, c] > 0:
            self.revisits += 1
        after = update_belief(before, p, self.calibration_prevalence, self.belief_eps)
        self.belief[r, c] = after
        self.visits[r, c] += 1
        entropy_drop = float(binary_entropy(before) - binary_entropy(after))

        new_true = 0
        cell = (r, c)
        if (cell not in self.detected and cell not in self.false_alarm_cells
                and is_confirmed(after, self.tau)):
            if label == 1:
                self.detected.add(cell)
                new_true = 1
                if self.first_detection_step is None:
                    self.first_detection_step = self.steps
            else:
                self.false_alarm_cells.add(cell)
        return entropy_drop, new_true

    def _local_patch(self) -> np.ndarray:
        """Belief, entropy and squashed visits around the drone, channel-major.

        Patch cells off the grid are 0 in every channel. Visits are squashed as
        ``v / (1 + v)`` so they stay in [0, 1).
        """
        k = self.patch // 2
        r, c = self.pos
        channels = np.zeros((3, self.patch, self.patch), dtype=float)
        r0, r1 = max(r - k, 0), min(r + k + 1, self.n)
        c0, c1 = max(c - k, 0), min(c + k + 1, self.n)
        pr0, pc0 = r0 - (r - k), c0 - (c - k)
        rows = slice(pr0, pr0 + (r1 - r0))
        cols = slice(pc0, pc0 + (c1 - c0))
        b = self.belief[r0:r1, c0:c1]
        v = self.visits[r0:r1, c0:c1]
        channels[0, rows, cols] = b
        channels[1, rows, cols] = binary_entropy(b)
        channels[2, rows, cols] = v / (1.0 + v)
        return channels.ravel()

    def _scalars(self) -> np.ndarray:
        """Remaining energy fraction, then row and column scaled to [0, 1]."""
        r, c = self.pos
        scale = max(self.n - 1, 1)
        return np.array([(self.budget - self.energy_spent) / self.budget,
                         r / scale, c / scale], dtype=float)

    def _coarse_belief(self) -> np.ndarray:
        """Mean-pool the belief grid down to ``global_map_size`` per side.

        Mean, not max: max pooling would let one confident cell dominate a whole
        region and hide the uncertainty structure the planner is meant to exploit.

        Grids that do not divide evenly are padded with the prior rather than
        with zeros. Zero means "certainly healthy", which is a claim the agent has
        no evidence for, and it would make the field edges look attractive to skip.
        """
        g = self.global_map_size
        n = self.n
        block = int(np.ceil(n / g))
        padded_n = block * g

        padded = np.full((padded_n, padded_n), self.prior, dtype=float)
        padded[:n, :n] = self.belief
        return padded.reshape(g, block, g, block).mean(axis=(1, 3))

    def _coarse_position(self) -> np.ndarray:
        """The agent's own position on the coarse grid.

        Without it the belief map is unanchored: the policy would see where the
        interesting regions are but not where it is relative to them, which is
        exactly the routing information the map was added to supply.

        Zero-padded, unlike the belief map — here zero means "not here", which is
        a claim the agent can make.
        """
        g = self.global_map_size
        block = int(np.ceil(self.n / g))
        r, c = self.pos
        coarse = np.zeros((g, g), dtype=float)
        coarse[min(r // block, g - 1), min(c // block, g - 1)] = 1.0
        return coarse

    def _obs(self) -> np.ndarray:
        """The 78 local values, then, if enabled, the 8x8 belief and position maps.

        Appending rather than replacing keeps the local patch, which carries the
        fine detail needed for the confirmation decision. The global map only
        supplies routing information.
        """
        parts = [self._local_patch(), self._scalars()]
        if self.include_global_map:
            parts += [self._coarse_belief().ravel(), self._coarse_position().ravel()]
        return np.concatenate(parts).astype(np.float64)


def make_field_env(config, seed: int = 0, temperature: float = 1.0,
                   tau: float | None = None, sigma: float | None = None,
                   classifier=None, checkpoint=None,
                   calibration_prevalence: float | None = None, **overrides):
    """Build a ``FieldScoutEnv`` from a config, seeded reproducibly.

    One factory shared by PPO training, the evaluation sweep and the τ sweep, so
    every planner meets an identically constructed environment. Building the
    environment twice, in two places, is how a baseline quietly ends up facing a
    different problem than the proposed method.

    ``classifier`` may be injected directly — tests do this with a synthetic logit
    pool. Otherwise it is built from the perception checkpoint. There is no
    surrogate fallback: a run that silently substitutes synthetic logits for a
    real classifier would produce a number indistinguishable from a measured one.

    The field's generator is a child stream of one ``numpy.random.SeedSequence``
    built from ``(seed, sigma)`` (``scoutfield.utils.seeding.field_rng``). ``T`` and
    ``tau`` do not enter it, so at a given seed every temperature and threshold meets
    the same fields. A run is reproducible from ``(agent, seed, T, tau, sigma)``.

    ``calibration_prevalence`` is the divisor of the belief update. Left as ``None``, it
    is read from stage 02 for the configured reference condition, the same record the
    reference temperature comes from; a record without it raises. Callers that inject a
    classifier read it once themselves and pass it, so it is not re-read per episode.
    """
    from scoutfield.envs.disease_field import DiseaseField
    from scoutfield.utils.seeding import field_rng

    env_cfg = config.section("env")
    tau = float(env_cfg["detect_threshold"] if tau is None else tau)
    sigma = float(env_cfg["cluster_sigma"] if sigma is None else sigma)

    if calibration_prevalence is None:
        calibration_prevalence = _calibration_prevalence(str(env_cfg["reference_condition"]))

    if classifier is None:
        from scoutfield.perception.adapter import CNNClassifier

        # Which split the agent observes through, and which fitted temperature the
        # sweep is relative to, are experimental conditions, not details. Both live
        # in the config so a run records which ones it was.
        condition = str(env_cfg["reference_condition"])
        if checkpoint is not None:
            classifier = CNNClassifier(
                checkpoint=checkpoint,
                temperature=temperature,
                reference_temperature=_reference_temperature(condition),
                rng=np.random.default_rng(seed),
                pool_split=str(env_cfg["pool_split"]),
            )
        else:
            classifier = CNNClassifier.from_store(
                str(env_cfg["pool_split"]),
                temperature=temperature,
                reference_temperature=_reference_temperature(condition),
                rng=np.random.default_rng(seed),
            )
    else:
        classifier.set_temperature(temperature)

    field = DiseaseField(
        size=int(env_cfg["grid"]),
        sigma=sigma,
        n_parents=float(env_cfg["n_parents"]),
        offspring_mean=float(env_cfg["offspring_mean"]),
        rng=field_rng(seed, sigma),
    )

    energy = env_cfg["energy"]
    observation = env_cfg["observation"]
    kwargs = {
        "budget": float(env_cfg["budget"]),
        "patch": int(env_cfg["patch"]),
        "prior": float(env_cfg["prior"]),
        "calibration_prevalence": float(calibration_prevalence),
        "detect_threshold": tau,
        "alpha": float(env_cfg["alpha"]),
        "lam": float(env_cfg["lam"]),
        "mu": float(env_cfg["mu"]),
        "e_hover": float(energy["hover"]),
        "e_translate": float(energy["translate"]),
        "belief_eps": float(env_cfg["belief_eps"]),
        "start": env_cfg["start"],
        "global_map_size": int(observation["global_map_size"]),
        "include_global_map": bool(observation["global_belief_map"]),
        "return_reserve": bool(energy["return_reserve"]),
    }
    kwargs.update(overrides)
    return FieldScoutEnv(field, classifier, **kwargs)


#: The two calibration points stage 02 fits, and the key each is stored under.
REFERENCE_CONDITIONS = {
    "lab_fitted": "lab_fitted_temperature",
    "shift_fitted": "shift_fitted_temperature",
}


def _reference_temperature(condition: str, required: bool = True, store=None) -> float:
    """The fitted temperature for ``condition``, read from stage 02 in the store.

    ``lab_fitted`` is the temperature fitted on PlantVillage validation;
    ``shift_fitted`` the one fitted on PlantDoc ``shift_fit``. Read rather than
    passed, so the planner sweep and the calibration run cannot disagree about
    where the calibrated point is. A missing calibration file raises.
    ``required=False`` returns 1.0 instead, and exists only for environment tests
    that ask for it explicitly.
    """
    if condition not in REFERENCE_CONDITIONS:
        raise KeyError(f"unknown reference condition {condition!r}; "
                       f"have {sorted(REFERENCE_CONDITIONS)}")
    from scoutfield.utils.artifacts import get_store

    store = store or get_store()
    data = store.pull_json("02_calibration", "calibration_sweep.json", required=required)
    if data is None:
        return 1.0
    key = REFERENCE_CONDITIONS[condition]
    if key not in data:
        raise KeyError(f"calibration_sweep.json in run {store.run_id} has no {key!r}; "
                       "it was written by an older stage 02. Re-run stage 02.")
    return float(data[key])


#: The diseased share of the split each temperature was fitted on, and its key.
CALIBRATION_PREVALENCE_KEYS = {
    "lab_fitted": "lab_fitted_calibration_prevalence",
    "shift_fitted": "shift_fitted_calibration_prevalence",
}


def _calibration_prevalence(condition: str, store=None) -> float:
    """``pi_cal`` for ``condition``: the diseased share of its calibration split.

    Read from ``calibration_sweep.json`` in stage 02, beside the fitted temperature,
    so the temperature and the base rate it was fitted at always come from one record.
    A missing file or a record without the key raises; there is no fallback value.
    """
    if condition not in CALIBRATION_PREVALENCE_KEYS:
        raise KeyError(f"unknown reference condition {condition!r}; "
                       f"have {sorted(CALIBRATION_PREVALENCE_KEYS)}")
    from scoutfield.utils.artifacts import get_store

    store = store or get_store()
    data = store.pull_json("02_calibration", "calibration_sweep.json", required=True)
    key = CALIBRATION_PREVALENCE_KEYS[condition]
    if key not in data:
        raise KeyError(f"calibration_sweep.json in run {store.run_id} has no {key!r}: "
                       "the belief update needs the diseased share of the split the "
                       "temperature was fitted on. It was written by an older stage 02. "
                       "Re-run stage 02.")
    return check_prevalence(data[key])


def coverage_ceiling(grid: int, budget: float, e_hover: float,
                     e_translate: float) -> float:
    """Upper bound on the fraction of cells reachable within the budget.

    Used to verify that ``configs/ppo_field32.yaml`` produces the intended ~40%
    regime: a budget that permits near-total coverage leaves nothing for a
    selective planner to gain.

    The bound is optimistic — it assumes every step is a unit move to an unvisited
    cell with no revisits — so measured coverage is lower. Both are reported.
    """
    steps = budget / (e_hover + e_translate)
    return min(1.0, steps / (grid * grid))
