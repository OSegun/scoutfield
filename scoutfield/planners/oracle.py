"""
Ground-truth oracle planner: a greedy clairvoyant reference, not an optimal planner.

Why an oracle is worth building
--------------------------------
A ratio between two planners says which did better. It does not say how much of the
*available* performance either of them captured. Without
an upper bound, "the learned planner underperformed" and "every planner
underperformed, and the learned one least badly" are indistinguishable — and they
support very different conclusions.

The oracle sees the true disease labels and plans against them under the same
energy budget. The gap between a planner and the oracle is its regret, and regret
is the quantity that makes performance across different fields, budgets and
temperatures comparable on one scale.

The oracle is not a competitor. It cheats, deliberately and visibly, and its
number is a ceiling rather than a baseline.

Optimality caveat
-----------------
Optimal routing under an energy budget is a variant of the orienteering problem
and is NP-hard, so a genuinely optimal oracle is out of reach at 32x32. A greedy
nearest-diseased-cell oracle is a *lower bound* on the true ceiling and must be
labelled as such wherever it appears. Overstating it as "optimal" would understate
every planner's regret, which is the flattering direction — reason enough to be
careful about it.
"""

from __future__ import annotations

import numpy as np

# The environment's own move table, so the oracle cannot drift from the moves and
# costs every other planner has.
from scoutfield.envs.energy import MOVES
from scoutfield.planners.base import Planner


class OraclePlanner(Planner):
    """A greedy clairvoyant reference: plans against the true labels, same budget.

    Pays exactly the same energy costs as every other planner. Baselines must not
    be advantaged through the interface, and neither may the oracle, or the regret
    it defines is meaningless.
    """

    def __init__(self, greedy: bool = True):
        self.greedy = greedy

    def reset(self, env) -> None:
        """Cache the true diseased-cell coordinates.

        Read here rather than in ``act`` so that the one place this planner
        touches ground truth is obvious.
        """
        self._targets = {(int(r), int(c))
                         for r, c in zip(*np.nonzero(np.asarray(env.field.labels) == 1))}

    def act(self, obs, env) -> int:
        """Step towards the nearest unconfirmed diseased cell.

        Distance is straight-line distance, the quantity the translation cost is
        proportional to, not Manhattan distance: diagonal moves cost more but cover
        more, and ranking by the wrong metric would make the ceiling reflect a
        different budget than the one every planner actually pays.

        The oracle still confirms detections through the classifier, so it
        inherits the same miscalibration the planners face. That isolates the
        routing ceiling from the perception ceiling; separating the two would take a
        variant with perfect confirmation, which this oracle is not.
        """
        remaining = self._targets - env.detected
        if not remaining:
            # Nothing left to seek. There is no stay action, so take the shortest
            # move, the cheapest step available.
            return self._cheapest_move()

        r, c = env.pos
        target = min(remaining, key=lambda t: np.hypot(t[0] - r, t[1] - c))
        return self._move_towards((r, c), target)

    @staticmethod
    def _cheapest_move() -> int:
        """The first move with the shortest flight, and so the lowest cost."""
        return int(np.argmin([np.hypot(dr, dc) for dr, dc in MOVES]))

    @staticmethod
    def _move_towards(pos, target) -> int:
        """The action from the move table that most reduces distance to ``target``."""
        r, c = pos
        best, best_d = 0, None
        for i, (dr, dc) in enumerate(MOVES):
            d = np.hypot(r + dr - target[0], c + dc - target[1])
            if best_d is None or d < best_d:
                best, best_d = i, d
        return best


def regret(planner_metric: float, oracle_metric: float) -> float:
    """Normalised regret, 1 - planner / oracle; 0 means the planner matched the oracle.

    The oracle is a greedy lower bound on the ceiling, not the ceiling, so a planner
    can score above it. Regret is then negative and is returned as such: clipping it
    to 0 would hide that the reference was beaten.

    Report regret on detections-per-joule, which is the project's headline metric,
    and separately on recall. A planner can have low regret on one and high regret
    on the other: overconfidence trades precision for recall, so that gap is where
    the interesting behaviour lives.
    """
    if oracle_metric <= 0:
        raise ValueError("oracle metric must be positive to define regret")
    return 1.0 - planner_metric / oracle_metric
