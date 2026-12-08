"""
Planners.

Hand-written baselines (``baselines``): Lawnmower, GreedyEntropy and Random. The learned
planner is PPO (``ppo``), and a ground-truth oracle (``oracle``) gives a greedy
clairvoyant reference that makes regret measurable.

Every planner meets the planner contract (``base.Planner``): ``act(obs, env) -> int``,
with an optional ``reset(env)``.
"""

from scoutfield.planners.base import Planner  # noqa: F401
from scoutfield.planners.baselines import (  # noqa: F401
    GreedyEntropyPlanner,
    LawnmowerPlanner,
    RandomPlanner,
    make_baseline,
)
from scoutfield.planners.oracle import OraclePlanner  # noqa: F401
from scoutfield.planners.ppo import PPOPlanner  # noqa: F401
