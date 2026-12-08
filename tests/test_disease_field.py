"""
The disease field: a Neyman-Scott cluster process and its Morisita index.

The planners' comparison is only interpretable if the field has the prevalence and
the aggregation the method states, and if a field is reproducible from its seed.
"""

from __future__ import annotations

import numpy as np
import pytest

from scoutfield.envs.disease_field import DiseaseField, morisita_index
from scoutfield.utils.seeding import field_rng


def _env_cfg():
    from scoutfield.config import load_config

    return load_config("configs/ppo_field32.yaml").section("env")


def _field(seed: int, sigma: float = 1.5, size: int = 32, **kw) -> DiseaseField:
    cfg = _env_cfg()
    return DiseaseField(size=size, sigma=sigma, n_parents=kw.get("n_parents", cfg["n_parents"]),
                        offspring_mean=kw.get("offspring_mean", cfg["offspring_mean"]),
                        rng=field_rng(seed, sigma))


def test_same_seed_and_sigma_give_the_same_field():
    """T-F1: a field is reproducible from (seed, sigma), and seeds differ."""
    assert np.array_equal(_field(3).labels, _field(3).labels)
    assert not np.array_equal(_field(3).labels, _field(4).labels)


def test_redraw_continues_the_same_stream():
    """A redraw gives a new layout, and the same sequence of layouts every time."""
    a, b = _field(5), _field(5)
    first = a.labels.copy()
    assert not np.array_equal(a.redraw(), first)
    b.redraw()
    assert np.array_equal(a.labels, b.labels)


def test_labels_are_binary_and_prevalence_is_their_mean():
    """T-F2."""
    f = _field(0)
    assert f.labels.shape == (32, 32)
    assert set(np.unique(f.labels)) <= {0, 1}
    assert f.prevalence == pytest.approx(f.labels.mean())


def test_prevalence_at_the_configured_parameters():
    """T-F3: the configured field has the prevalence the method states.

    The parameters generate an absolute count of diseased cells, not a density, so
    prevalence is measured at this grid size rather than assumed.
    """
    cfg = _env_cfg()
    prevalence = np.mean([_field(s, sigma=cfg["cluster_sigma"]).prevalence for s in range(30)])
    assert 0.15 <= prevalence <= 0.19, (
        f"prevalence {prevalence:.4f} is outside [0.15, 0.19]; "
        "retune env.n_parents in configs/ppo_field32.yaml"
    )


def test_offspring_off_the_grid_are_discarded():
    """T-F4: a tiny grid with wide spread loses most offspring and still has the right shape."""
    f = DiseaseField(size=3, sigma=20.0, n_parents=5, offspring_mean=50,
                     rng=np.random.default_rng(0))
    assert f.labels.shape == (3, 3)
    assert set(np.unique(f.labels)) <= {0, 1}


def test_a_field_with_no_parents_is_healthy():
    f = DiseaseField(size=8, sigma=1.0, n_parents=0, offspring_mean=10,
                     rng=np.random.default_rng(0))
    assert f.labels.sum() == 0
    assert f.prevalence == 0.0


def test_morisita_matches_the_formula_on_a_hand_example():
    """T-F5: four 2x2 quadrats holding 3, 1, 0 and 0 diseased cells.

    I = Q * sum x(x-1) / (N(N-1)) = 4 * (3*2 + 0) / (4*3) = 2.
    """
    labels = np.array([[1, 1, 1, 0],
                       [1, 0, 0, 0],
                       [0, 0, 0, 0],
                       [0, 0, 0, 0]])
    assert morisita_index(labels, 2) == pytest.approx(2.0)


def test_morisita_is_nan_below_two_cells_and_refuses_uneven_quadrats():
    one = np.zeros((4, 4), dtype=int)
    one[0, 0] = 1
    assert np.isnan(morisita_index(one, 2))
    assert np.isnan(morisita_index(np.zeros((4, 4)), 2))
    with pytest.raises(ValueError):
        morisita_index(np.zeros((6, 6)), 4)


def test_morisita_on_a_random_field_and_as_clustering_rises():
    """Near its random-field value when cells are independent; rising as sigma shrinks.

    Cells are binary, so a 4x4 quadrat holds a binomial count, not a Poisson one,
    and the index of a random field is (m - 1) / m for m cells per quadrat: 15/16.
    """
    from scoutfield.config import load_config

    quadrat = int(load_config("configs/sweep.yaml")["morisita_quadrat"])
    m = quadrat * quadrat
    rng = np.random.default_rng(0)
    uniform = [morisita_index((rng.random((32, 32)) < 0.17).astype(int), quadrat)
               for _ in range(30)]
    assert abs(np.mean(uniform) - (m - 1) / m) < 0.03

    by_sigma = {s: np.mean([_field(k, sigma=s).morisita_index(quadrat) for k in range(30)])
                for s in (0.75, 1.5, 3.0)}
    assert by_sigma[3.0] > 1.0
    assert by_sigma[0.75] > by_sigma[1.5] > by_sigma[3.0]
