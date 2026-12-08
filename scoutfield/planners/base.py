"""
The planner contract every planner meets, learned or hand-written.

``act(obs, env) -> int`` returns an action index in ``[0, env.n_actions)``.
``reset(env)`` is called once per episode, after ``env.reset()``, and may be a no-op.
A planner may read the environment (the oracle reads the true labels, GreedyEntropy
reads the belief and visit counts), but every planner goes through the same
evaluation loop, sees the same observation and pays the same energy.
"""

from __future__ import annotations


class Planner:
    """Base class for planners. Subclasses implement ``act``."""

    def reset(self, env) -> None:
        """Prepare for a new episode. The default does nothing."""

    def act(self, obs, env) -> int:  # pragma: no cover - abstract
        raise NotImplementedError
