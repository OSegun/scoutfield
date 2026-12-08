"""
The per-cell Bayesian belief update and the confirmation rule.

    odds(b') = odds(b) * [p / (1 - p)] / [pi_cal / (1 - pi_cal)]

``pi_cal`` is the diseased share of the split the classifier's temperature was fitted
on; every cell starts at the field prior ``pi``. Miscalibration has to act on belief as
a systematic bias, in one direction, for the study to mean anything. The last test
checks that mechanism directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from scoutfield.envs.belief import binary_entropy, is_confirmed, update_belief

#: Field prior (every cell's starting belief) and an example calibration prevalence,
#: deliberately far apart, as they are on PlantDoc.
PI, PI_CAL, EPS = 0.15, 0.72, 1e-6


def _odds(x):
    return x / (1 - x)


def test_update_matches_the_odds_equation():
    """T-B1, on hand-computed values."""
    for b, p in [(0.15, 0.9), (0.4, 0.3), (0.7, 0.99), (0.15, 0.05)]:
        expected_odds = _odds(b) * _odds(p) / _odds(PI_CAL)
        expected = expected_odds / (1 + expected_odds)
        assert update_belief(b, p, PI_CAL, EPS) == pytest.approx(expected, rel=1e-12)


def test_a_report_equal_to_the_calibration_prevalence_carries_no_evidence():
    """T-B2: p = pi_cal leaves any belief where it was."""
    for b in (0.05, 0.15, 0.6, 0.95):
        assert update_belief(b, PI_CAL, PI_CAL, EPS) == pytest.approx(b, rel=1e-12)


def test_one_look_gives_the_true_posterior_at_the_field_prior():
    """A classifier exactly calibrated at prevalence pi_cal, one look from the field prior.

    Images carry a scalar feature x, Gaussian with mean +1 for diseased and -1 for
    healthy cells, unit variance. The classifier reports the exact posterior at the
    calibration prevalence, ``P_cal(diseased | x)``. One look from the field prior must
    give ``P(diseased | x)`` at the field prior, computed here by Bayes' rule from the
    two densities, without the belief module.
    """
    x = np.linspace(-4.0, 4.0, 81)
    f1 = np.exp(-0.5 * (x - 1.0) ** 2)
    f0 = np.exp(-0.5 * (x + 1.0) ** 2)
    p = PI_CAL * f1 / (PI_CAL * f1 + (1 - PI_CAL) * f0)
    truth = PI * f1 / (PI * f1 + (1 - PI) * f0)
    got = update_belief(np.full(x.size, PI), p, PI_CAL, EPS)
    np.testing.assert_allclose(got, truth, rtol=1e-10)


def test_order_of_two_reports_does_not_matter():
    """T-B3."""
    a = update_belief(update_belief(0.15, 0.8, PI_CAL, EPS), 0.3, PI_CAL, EPS)
    b = update_belief(update_belief(0.15, 0.3, PI_CAL, EPS), 0.8, PI_CAL, EPS)
    assert a == pytest.approx(b, rel=1e-12)


def test_reports_of_zero_and_one_stay_finite_and_inside_the_bounds():
    """T-B4: belief is clipped to [eps, 1 - eps].

    Started near each bound, so that the update would cross it without the clip.
    """
    hi = update_belief(0.99, 1.0, PI_CAL, EPS)
    lo = update_belief(0.01, 0.0, PI_CAL, EPS)
    assert np.isfinite(hi) and np.isfinite(lo)
    assert 0.0 < lo <= hi < 1.0
    assert hi == pytest.approx(1 - EPS)
    assert lo == pytest.approx(EPS)


def test_a_higher_report_never_gives_a_lower_posterior():
    """T-B5: belief is monotone in p."""
    p = np.linspace(0.0, 1.0, 501)
    for b in (0.05, 0.15, 0.5, 0.9):
        post = update_belief(np.full_like(p, b), p, PI_CAL, EPS)
        assert np.all(np.diff(post) >= 0)


@pytest.mark.parametrize("bad", [None, 0.0, 1.0, -0.1, 1.5])
def test_a_missing_or_impossible_calibration_prevalence_raises(bad):
    """No divisor, or one with infinite log-odds, stops the update."""
    with pytest.raises(ValueError, match="calibration_prevalence"):
        update_belief(0.15, 0.5, bad, EPS)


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

    One fixed set of logits for diseased cells, one look each from the field prior.
    Lowering T (overconfident) raises the mean belief and the share of cells called;
    raising T (underconfident) lowers both. The hard predictions, the sign of each
    logit, are identical at every T.

    One look, because that is what a sweep that never revisits receives. Over
    several looks the mean need not be monotone in T: an overconfident wrong report
    drags a cell's belief hard the other way.
    """
    rng = np.random.default_rng(0)
    logits = rng.normal(0.9, 1.0, size=20000)

    def after_one_look(T):
        return update_belief(np.full(logits.size, PI), 1 / (1 + np.exp(-logits / T)),
                             PI_CAL, EPS)

    beliefs = {T: after_one_look(T) for T in (0.3, 1.0, 4.0)}
    preds = {T: (logits / T > 0) for T in beliefs}
    assert all(np.array_equal(preds[0.3], v) for v in preds.values())
    assert beliefs[0.3].mean() > beliefs[1.0].mean() > beliefs[4.0].mean()
    called = {T: float(np.mean(b >= 0.75)) for T, b in beliefs.items()}
    assert called[0.3] > called[1.0] > called[4.0]
