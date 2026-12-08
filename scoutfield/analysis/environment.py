"""
Properties of the simulated field, measured rather than asserted.

Aggregation is the dial ``sigma`` turns in the Neyman-Scott field, and it is measured
with the Morisita index (Morisita, 1962) rather than assumed. Prevalence is measured
alongside it, because a change in prevalence moves planner performance on its own.
"""

from __future__ import annotations

import numpy as np


def field_statistics(env_cfg: dict, sigmas, n_seeds: int, quadrat: int) -> dict:
    """Prevalence and Morisita index per cluster scale, over ``n_seeds`` fields.

    ``env_cfg`` is the ``env`` section of ``configs/ppo_field32.yaml`` and ``quadrat``
    the Morisita quadrat side in cells (``morisita_quadrat`` in configs/sweep.yaml).
    Each field is seeded as the environment seeds its field, from ``(seed, sigma)``.
    Returns ``{"<sigma>": {"morisita_mean", "morisita_sd", "prevalence_mean",
    "n_seeds", "quadrat"}}``.
    """
    from scoutfield.envs.disease_field import DiseaseField
    from scoutfield.utils.seeding import field_rng

    out = {}
    for sigma in sigmas:
        fields = [
            DiseaseField(size=int(env_cfg["grid"]), sigma=float(sigma),
                         n_parents=float(env_cfg["n_parents"]),
                         offspring_mean=float(env_cfg["offspring_mean"]),
                         rng=field_rng(seed, float(sigma)))
            for seed in range(int(n_seeds))
        ]
        morisita = np.array([f.morisita_index(quadrat) for f in fields], dtype=float)
        prevalence = np.array([f.prevalence for f in fields], dtype=float)
        out[f"{float(sigma):g}"] = {
            "morisita_mean": float(np.nanmean(morisita)),
            "morisita_sd": float(np.nanstd(morisita)),
            "prevalence_mean": float(prevalence.mean()),
            "n_seeds": int(n_seeds),
            "quadrat": int(quadrat),
        }
    return out
