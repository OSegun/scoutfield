"""
scoutfield
==========
Calibration-aware informative path planning for energy-constrained aerial crop scouting.

A fine-tuned EfficientNet-B0 classifier reports a probability of disease for each cell a
simulated drone looks at; temperature scaling changes how well calibrated those reports
are while holding accuracy fixed; and planners (a Lawnmower sweep, GreedyEntropy,
Random, PPO and a greedy clairvoyant oracle) fly a 32x32 disease field under an energy
budget, updating a per-cell Bayesian belief from the reports.

    perception/   the classifier, its calibration and the logit pools
    envs/         the disease field, energy model, belief update and environment
    planners/     the baselines, PPO and the oracle
    analysis/     statistics and the results summary
    app/          the exported models and the demonstration

This is a library: importable, side-effect free, no CLI. Runnable entry points live in
``experiments/``.
"""

__version__ = "0.2.0"
