"""
The per-cell Bayesian belief update and the confirmation rule.

    odds(b') = odds(b) * [p / (1 - p)] / [pi / (1 - pi)]

Miscalibration has to act on belief as a systematic bias, in one direction, for the
study to mean anything. The last test checks that mechanism directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from scoutfield.envs.belief import binary_entropy, is_confirmed, update_belief

PI, EPS = 0.15, 1e-6


def _odds(x):
    return x / (1 - x)


def test_update_matches_the_odds_equation():
    """T-B1, on hand-computed values."""
    for b, p in [(0.15, 0.9), (0.4, 0.3), (0.7, 0.99), (0.15, 0.05)]:
        expected_odds = _odds(b) * _odds(p) / _odds(PI)
        expected = expected_odds / (1 + expected_odds)
        assert update_belief(b, p, PI, EPS) == pytest.approx(expected, rel=1e-12)


def test_a_report_equal_to_the_prior_carries_no_evidence():
    """T-B2: p = pi leaves the belief where it was."""
    for b in (0.05, 0.15, 0.6):
        assert update_belief(b, PI, PI, EPS) == pytest.approx(b, rel=1e-12)


def test_from_the_prior_one_report_gives_the_reported_probability():
    """Starting at the prior, the posterior equals the classifier's probability."""
    assert update_belief(PI, 0.985, PI, EPS) == pytest.approx(0.985, rel=1e-12)


def test_order_of_two_reports_does_not_matter():
    """T-B3."""
    a = update_belief(update_belief(0.15, 0.8, PI, EPS), 0.3, PI, EPS)
    b = update_belief(update_belief(0.15, 0.3, PI, EPS), 0.8, PI, EPS)
    assert a == pytest.approx(b, rel=1e-12)


def test_reports_of_zero_and_one_stay_finite_and_inside_the_bounds():
    """T-B4: belief is clipped to [eps, 1 - eps]."""
    hi = update_belief(0.15, 1.0, PI, EPS)
    lo = update_belief(0.15, 0.0, PI, EPS)
    assert np.isfinite(hi) and np.isfinite(lo)
    assert 0.0 < lo <= hi < 1.0
    assert hi == pytest.approx(1 - EPS)
    assert lo == pytest.approx(EPS)


def test_a_higher_report_never_gives_a_lower_posterior():
    """T-B5."""
    p = np.linspace(0.0, 1.0, 501)
    post = update_belief(np.full_like(p, 0.3), p, PI, EPS)
    assert np.all(np.diff(post) >= 0)


def test_confirmation_fires_at_the_threshold_inclusive():
    """T-B6: a cell is called when belief >= tau."""
    assert is_confirmed(0.75, 0.75)
    assert is_confirmed(0.80, 0.75)
    assert not is_confirmed(0.7499999, 0.75)


def test_entropy_in_bits():
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.0) == 0.0 and binary_entropy(1.0) == 0.0
    assert binary_entropy(0.15) == pytest.approx(0.6098403047, rel=1e-9)


def test_miscalibration_biases_belief_in_one_direction():
    """T-B7: the mechanism the project rests on.

    One fixed set of logits for diseased cells, one look each from the prior.
    Lowering T (overconfident) raises the mean belief and the share of cells called;
    raising T (underconfident) lowers both. The hard predictions, the sign of each
    logit, are identical at every T.

    One look, because that is what a sweep that never revisits receives. Over
    several looks the mean is not monotone in T: an overconfident wrong report
    drags a cell's belief hard the other way, and the prior correction makes even
    an uninformative report of 0.5 count as evidence of disease when the prior is
    0.15.
    """
    rng = np.random.default_rng(0)
    logits = rng.normal(0.9, 1.0, size=20000)

    def after_one_look(T):
        return update_belief(np.full(logits.size, PI), 1 / (1 + np.exp(-logits / T)), PI, EPS)

    beliefs = {T: after_one_look(T) for T in (0.3, 1.0, 4.0)}
    preds = {T: (logits / T > 0) for T in beliefs}
    assert all(np.array_equal(preds[0.3], v) for v in preds.values())
    assert beliefs[0.3].mean() > beliefs[1.0].mean() > beliefs[4.0].mean()
    called = {T: float(np.mean(b >= 0.75)) for T, b in beliefs.items()}
    assert called[0.3] > called[1.0] > called[4.0]
