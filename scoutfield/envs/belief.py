"""
The per-cell belief that a cell is diseased, and how one classifier report moves it.

Each cell holds a belief ``b``: the probability, given everything observed so far,
that the cell is diseased. Every cell starts at the prior ``pi`` (0.15). When the drone
looks at a cell, the classifier reports a probability ``p`` that the image shows
disease, and the belief is updated by Bayes' rule in odds form:

    odds(b') = odds(b) * [p / (1 - p)] / [pi / (1 - pi)],    odds(x) = x / (1 - x)

``p / (1 - p)`` is the classifier's posterior odds. Dividing by the prior odds turns it
into a likelihood ratio, the evidence carried by one image, so a report of ``p = pi``
leaves the belief unchanged. Reports multiply, so the order of two reports does not
matter. Because the classifier's ``p`` enters the update directly, a miscalibrated
classifier biases the belief systematically, in one direction, rather than adding
noise: an overconfident ``p`` pushes belief too far, an underconfident one not far
enough. That is the mechanism the project studies.

The update runs in log-odds for numerical stability. Both ``p`` and the updated belief
are clipped to ``[eps, 1 - eps]`` (``env.belief_eps`` in ``configs/ppo_field32.yaml``),
so a report of exactly 0 or 1 gives a finite belief strictly inside (0, 1).

Entropy is the binary entropy in bits, 0 for a certain cell and 1 for ``b = 0.5``.
"""

from __future__ import annotations

import numpy as np


def logit(x):
    """Log-odds, ``log(x / (1 - x))``."""
    x = np.asarray(x, dtype=float)
    return np.log(x) - np.log1p(-x)


def update_belief(belief, p, prior: float, eps: float):
    """Posterior belief after one report ``p``, from belief ``belief`` and prior ``prior``."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    b = np.clip(np.asarray(belief, dtype=float), eps, 1.0 - eps)
    z = logit(b) + logit(p) - logit(prior)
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
