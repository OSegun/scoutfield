"""
The per-cell belief that a cell is diseased, and how one classifier report moves it.

Each cell holds a belief ``b``: the probability, given everything observed so far,
that the cell is diseased. Every cell starts at the field prior ``pi`` (0.15). When the
drone looks at a cell, the classifier reports a probability ``p`` that the image shows
disease, and the belief is updated by Bayes' rule in odds form:

    odds(b') = odds(b) * [p / (1 - p)] / [pi_cal / (1 - pi_cal)],    odds(x) = x / (1 - x)

``pi_cal`` is the calibration prevalence: the share of diseased images in the split the
classifier's temperature was fitted on. A calibrated ``p`` is a posterior at that
split's base rate, so its odds are the prior odds ``pi_cal / (1 - pi_cal)`` times the
likelihood ratio ``f(image | diseased) / f(image | healthy)``. Dividing by the
calibration prior odds leaves the likelihood ratio, the evidence carried by one image,
and multiplying it into the cell's odds applies that evidence at the field's own base
rate (Saerens, Latinne & Decaestecker, 2002). The field prior is therefore the starting
belief but not the divisor: dividing by the field prior would count the calibration
split's base rate as evidence.

A report of ``p = pi_cal`` carries no evidence and leaves the belief unchanged. Reports
multiply, so the order of two reports does not matter. Because the classifier's ``p``
enters the update directly, a miscalibrated classifier biases the belief
systematically, in one direction, rather than adding noise: an overconfident ``p``
pushes belief too far, an underconfident one not far enough. That is the mechanism the
project studies.

The update runs in log-odds for numerical stability. Both ``p`` and the updated belief
are clipped to ``[eps, 1 - eps]`` (``env.belief_eps`` in ``configs/ppo_field32.yaml``),
so a report of exactly 0 or 1 gives a finite belief strictly inside (0, 1).

Entropy is the binary entropy in bits, 0 for a certain cell and 1 for ``b = 0.5``.

Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a
classifier to new a priori probabilities: A simple procedure. Neural Computation,
14(1), 21-41. https://doi.org/10.1162/089976602753284446
"""

from __future__ import annotations

import numpy as np


def logit(x):
    """Log-odds, ``log(x / (1 - x))``."""
    x = np.asarray(x, dtype=float)
    return np.log(x) - np.log1p(-x)


def check_prevalence(calibration_prevalence: float) -> float:
    """Return ``calibration_prevalence`` as a float, or raise if it is not in (0, 1).

    A prevalence of 0 or 1 has infinite log-odds, and a missing one (``None``) means
    the stage 02 record that should carry it is absent or out of date.
    """
    if calibration_prevalence is None:
        raise ValueError("calibration_prevalence is required: the diseased share of the "
                         "split the temperature was fitted on, from stage 02")
    value = float(calibration_prevalence)
    if not 0.0 < value < 1.0:
        raise ValueError(f"calibration_prevalence must lie strictly inside (0, 1), "
                         f"got {value}")
    return value


def update_belief(belief, p, calibration_prevalence: float, eps: float):
    """Posterior belief after one report ``p``.

    ``calibration_prevalence`` is ``pi_cal``, the diseased share of the split the
    classifier's temperature was fitted on; its odds are divided out of ``p``.
    """
    pi_cal = check_prevalence(calibration_prevalence)
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    b = np.clip(np.asarray(belief, dtype=float), eps, 1.0 - eps)
    z = logit(b) + logit(p) - logit(pi_cal)
    posterior = 1.0 / (1.0 + np.exp(-z))
    out = np.clip(posterior, eps, 1.0 - eps)
    return float(out) if out.ndim == 0 else out


def binary_entropy(b):
    """Binary entropy in bits, ``-b log2 b - (1 - b) log2 (1 - b)``; 0 at b = 0 or 1."""
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(b * np.log2(b) + (1.0 - b) * np.log2(1.0 - b))
    h = np.where((b <= 0.0) | (b >= 1.0), 0.0, h)
    return float(h) if h.ndim == 0 else h


def is_confirmed(belief: float, tau: float) -> bool:
    """A cell is called diseased when its belief reaches the threshold: ``b >= tau``."""
    return bool(belief >= tau)
