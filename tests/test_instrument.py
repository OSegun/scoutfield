"""
The calibration instrument: the classifier adapter and the calibration error.

Temperature scaling divides every logit by one positive number. The sign of a logit
cannot change, so the hard prediction cannot change, while the reported probability
does. Every test here guards one side of that property.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest


def _synthetic_pool(mu: float = 0.9, n: int = 4000, seed: int = 0):
    """A logit pool with known separation, standing in for a trained network.

    The adapter's contract is about the shape and temperature-independence of what
    ``observe`` returns, none of which depends on the logits coming from a real
    network, so this exercises the contract without a checkpoint.
    """
    rng = np.random.default_rng(seed)
    return {0: rng.normal(-mu, 1.0, n), 1: rng.normal(mu, 1.0, n)}


# ------------------------------------------------------------- the adapter

def test_observe_takes_only_the_true_label():
    """``observe(true_label) -> (probability, prediction)``: the environment's only
    contact with the classifier."""
    from scoutfield.perception.adapter import CNNClassifier

    params = [p for p in inspect.signature(CNNClassifier.observe).parameters if p != "self"]
    assert params == ["true_label"], params


def test_observe_returns_probability_and_prediction():
    from scoutfield.perception.adapter import CNNClassifier

    clf = CNNClassifier(logit_pool=_synthetic_pool(), temperature=1.0)
    p, yhat = clf.observe(1)
    assert isinstance(p, float) and 0.0 <= p <= 1.0
    assert yhat in (0, 1)


def test_prediction_is_independent_of_temperature():
    """Same seed, same draws: temperature moves the probability, never the label."""
    from scoutfield.perception.adapter import CNNClassifier

    pool = _synthetic_pool()
    preds, probs = {}, {}
    for T in (0.3, 1.0, 4.0):
        clf = CNNClassifier(logit_pool=pool, temperature=T, rng=np.random.default_rng(7))
        drawn = [clf.observe(i % 2) for i in range(500)]
        probs[T] = [p for p, _ in drawn]
        preds[T] = [yhat for _, yhat in drawn]

    assert preds[0.3] == preds[1.0] == preds[4.0], "hard prediction moved with temperature"
    assert probs[0.3] != probs[1.0], "temperature did not change the reported probability"


def test_pool_accuracy_is_invariant_to_temperature():
    """Pool accuracy, to four decimal places, across the sweep's temperatures."""
    from scoutfield.perception.adapter import CNNClassifier

    pool = _synthetic_pool()
    accs = {round(CNNClassifier(logit_pool=pool, temperature=T).accuracy, 4)
            for T in (0.3, 0.5, 1.0, 2.0, 3.0, 4.0)}
    assert len(accs) == 1, f"instrument broken: {accs}"


def test_refuses_to_invent_a_surrogate():
    """With no checkpoint and no pool it fails loudly: a silent fallback to synthetic
    logits would make a fabricated result indistinguishable from a measured one."""
    from scoutfield.perception.adapter import CNNClassifier

    with pytest.raises(ValueError, match="logit_pool"):
        CNNClassifier(temperature=1.0)


def test_sweep_is_relative_to_the_fitted_temperature():
    """ECE bottoms out at sweep T = 1 and rises in both directions.

    Raw network logits are miscalibrated, so this holds only because the sweep is
    applied to logits already divided by the fitted temperature.
    """
    from scoutfield.perception.calibrate import fit_temperature, summarise

    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=20000)
    logits = rng.normal(np.where(labels == 1, 0.9, -0.9), 1.0)

    s = summarise(logits, labels, [0.3, 1.0, 4.0], fit_temperature(logits, labels))
    ece = {t: v["ece"] for t, v in s["sweep"].items()}
    assert ece["1"] < ece["0.3"], ece
    assert ece["1"] < ece["4"], ece


# ------------------------------------------------------------------ ECE

def test_ece_on_a_hand_computed_example():
    """T-C1: three non-empty bins of the fifteen.

    Bin (0.6, 0.6667]: confidences 0.62, 0.64, right 1 of 2; gap |0.63 - 0.5| = 0.13.
    Bin (0.8, 0.8667]: confidence 0.85, right;               gap |0.85 - 1|   = 0.15.
    Bin (0.9333, 1]:   confidences 0.95, 0.97, right 2 of 2; gap |0.96 - 1|   = 0.04.
    ECE = (2 * 0.13 + 1 * 0.15 + 2 * 0.04) / 5 = 0.098.
    """
    from scoutfield.perception.metrics import expected_calibration_error

    conf = np.array([0.62, 0.64, 0.85, 0.95, 0.97])
    correct = np.array([1, 0, 1, 1, 1])
    assert expected_calibration_error(conf, correct, n_bins=15) == pytest.approx(0.098)


def test_ece_uses_half_open_bins():
    """A confidence exactly on an edge belongs to the bin below it: (lo, hi]."""
    from scoutfield.perception.metrics import expected_calibration_error

    # 0.6 sits on the edge between (0.5333, 0.6] and (0.6, 0.6667]. Alone in its bin,
    # its gap is |0.6 - 1| either way, so test against a second point that shares the
    # lower bin only if the edge is assigned downwards.
    conf = np.array([0.6, 0.55])
    correct = np.array([1, 0])
    # Same bin: |0.575 - 0.5| = 0.075. Different bins would give (0.4 + 0.55) / 2.
    assert expected_calibration_error(conf, correct, n_bins=15) == pytest.approx(0.075)


def test_ece_equals_absolute_signed_error_when_every_bin_has_one_sign():
    """When every bin is overconfident, ECE is the signed error itself."""
    from scoutfield.perception.metrics import (
        confidence_and_correctness,
        expected_calibration_error,
        signed_calibration_error,
    )

    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, size=20000)
    logits = rng.normal(np.where(labels == 1, 0.9, -0.9), 1.0) / 0.3  # overconfident
    probs = 1 / (1 + np.exp(-logits))
    conf, correct = confidence_and_correctness(probs, labels)
    ece = expected_calibration_error(conf, correct)
    signed = signed_calibration_error(probs, labels)
    assert signed > 0
    assert ece == pytest.approx(abs(signed), rel=1e-9)


def test_ece_is_smallest_near_the_fitted_temperature():
    from scoutfield.perception.calibrate import fit_temperature
    from scoutfield.perception.metrics import (
        confidence_and_correctness,
        expected_calibration_error,
    )

    rng = np.random.default_rng(5)
    labels = rng.integers(0, 2, size=20000)
    logits = rng.normal(np.where(labels == 1, 0.9, -0.9), 1.0) * 2.5  # raw: overconfident
    t_fit = fit_temperature(logits, labels)

    def ece_at(t):
        conf, correct = confidence_and_correctness(1 / (1 + np.exp(-logits / t)), labels)
        return expected_calibration_error(conf, correct)

    assert ece_at(t_fit) < ece_at(t_fit * 0.5)
    assert ece_at(t_fit) < ece_at(t_fit * 2.0)


def test_ece_of_nothing_is_nan():
    from scoutfield.perception.metrics import expected_calibration_error

    assert np.isnan(expected_calibration_error(np.array([]), np.array([])))
