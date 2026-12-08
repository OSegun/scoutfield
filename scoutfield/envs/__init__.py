"""
Environments: the disease field, the belief update, the energy model, and the scouting
environment built from them.

    disease_field  Neyman-Scott cluster process and Morisita index
    belief         per-cell Bayesian update, entropy, confirmation rule
    energy         move set, step cost, stopping rule
    field_env      FieldScoutEnv, the environment every planner runs in
    gym_wrapper    the Gymnasium adapter used by PPO training
"""

from scoutfield.envs.field_env import FieldScoutEnv  # noqa: F401
