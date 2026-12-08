"""
The three hand-written baseline planners.

* ``LawnmowerPlanner``: a fixed coverage sweep that ignores what it observes.
* ``GreedyEntropyPlanner``: a one-step myopic planner that moves to the most uncertain
  neighbour.
* ``RandomPlanner``: a uniformly random move, the lower reference.

Each takes a seeded ``numpy.random.Generator``; the sweep seeds it with the evaluation
seed, so a run is reproducible from ``(agent, seed, T, tau, sigma)``.
"""

from __future__ import annotations

import numpy as np

from scoutfield.envs.belief import binary_entropy
from scoutfield.envs.energy import MOVES
from scoutfield.planners.base import Planner

#: Action index for each (d_row, d_col) step.
_ACTION = {move: i for i, move in enumerate(MOVES)}


def step_towards(pos: tuple[int, int], target: tuple[int, int]) -> int:
    """The action that moves one cell from ``pos`` straight towards ``target``.

    Each coordinate moves by the sign of its difference, so the step is diagonal when
    both differ. ``pos`` must differ from ``target``.
    """
    dr = int(np.sign(target[0] - pos[0]))
    dc = int(np.sign(target[1] - pos[1]))
    if (dr, dc) == (0, 0):
        raise ValueError(f"already at the target {target}")
    return _ACTION[(dr, dc)]


def boustrophedon_waypoints(n: int) -> list[tuple[int, int]]:
    """Every cell of an ``n x n`` grid in boustrophedon order.

    Rows are swept along the column axis: row 0 west to east, row 1 east to west, and
    so on, alternating. Consecutive waypoints are neighbouring cells.
    """
    out = []
    for r in range(n):
        cols = range(n) if r % 2 == 0 else range(n - 1, -1, -1)
        out.extend((r, c) for c in cols)
    return out


class LawnmowerPlanner(Planner):
    """Fixed boustrophedon sweep, starting at the waypoint nearest the start cell.

    The waypoints are every cell in boustrophedon order (``boustrophedon_waypoints``).
    At ``reset`` the planner picks the waypoint nearest the drone (straight-line
    distance; the first in sweep order on a tie) and from then on moves one cell
    towards the next waypoint. On reaching the last waypoint it turns round and
    follows the list backwards, and so on, until the energy runs out. It ignores the
    belief entirely.
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self._waypoints: list[tuple[int, int]] = []
        self._index = 0
        self._direction = 1

    def reset(self, env) -> None:
        self._waypoints = boustrophedon_waypoints(env.n)
        r, c = env.pos
        distances = [np.hypot(wr - r, wc - c) for wr, wc in self._waypoints]
        self._index = int(np.argmin(distances))
        self._direction = 1

    def act(self, obs, env) -> int:
        if not self._waypoints:
            self.reset(env)
        while self._waypoints[self._index] == tuple(env.pos):
            self._advance()
        return step_towards(tuple(env.pos), self._waypoints[self._index])

    def _advance(self) -> None:
        last = len(self._waypoints) - 1
        if last == 0:
            raise RuntimeError("a one-cell field has nowhere to sweep")
        nxt = self._index + self._direction
        if not 0 <= nxt <= last:
            self._direction = -self._direction
            nxt = self._index + self._direction
        self._index = nxt


class GreedyEntropyPlanner(Planner):
    """Move to the neighbour with the highest ``entropy - visit_penalty * visits``.

    Only the eight neighbours on the grid are scored; moves that would leave the grid
    are never chosen. Entropy is the binary entropy, in bits, of the neighbour's
    current belief, and ``visits`` the number of looks already taken there, so the
    penalty steers the planner away from cells it has already examined. Exact ties
    are broken uniformly at random with the planner's generator. The score is not
    divided by the move's cost.
    """

    def __init__(self, rng: np.random.Generator, visit_penalty: float):
        self.rng = rng
        self.visit_penalty = float(visit_penalty)

    def act(self, obs, env) -> int:
        r, c = env.pos
        actions, scores = [], []
        for a, (dr, dc) in enumerate(MOVES):
            nr, nc = r + dr, c + dc
            if 0 <= nr < env.n and 0 <= nc < env.n:
                actions.append(a)
                scores.append(float(binary_entropy(env.belief[nr, nc]))
                              - self.visit_penalty * float(env.visits[nr, nc]))
        scores = np.asarray(scores)
        best = np.flatnonzero(scores == scores.max())
        return int(actions[int(self.rng.choice(best))])


class RandomPlanner(Planner):
    """A uniformly random move among all eight, including moves off the grid."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self, obs, env) -> int:
        return int(self.rng.integers(len(MOVES)))


#: The sweep's names for the baselines (``agents`` in configs/sweep.yaml).
BASELINE_NAMES = ("lawnmower", "random", "greedy_entropy")


def make_baseline(name: str, rng: np.random.Generator, settings) -> Planner:
    """Build a baseline by its sweep name.

    ``settings`` is the ``planners`` section of ``configs/sweep.yaml``, which holds
    each planner's parameters.
    """
    if name == "lawnmower":
        return LawnmowerPlanner(rng)
    if name == "random":
        return RandomPlanner(rng)
    if name == "greedy_entropy":
        return GreedyEntropyPlanner(rng, settings["greedy_entropy"]["visit_penalty"])
    raise KeyError(f"unknown baseline {name!r}; have {', '.join(BASELINE_NAMES)}")
