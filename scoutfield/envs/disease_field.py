"""
The simulated disease field: where disease is, and how clustered it is.

Disease in a crop is aggregated, not scattered uniformly (Heck et al., 2021), so the
field is drawn from a Neyman-Scott cluster process, a two-stage Poisson construction:

1. The number of parent foci is Poisson with mean ``n_parents``. Each parent is placed
   uniformly at random in the continuous square ``[0, size) x [0, size)``.
2. Each parent has a Poisson number of offspring with mean ``offspring_mean``. Each
   offspring is displaced from its parent by an isotropic Gaussian with standard
   deviation ``sigma`` cells along each axis.
3. An offspring at continuous position ``(y, x)`` falls in cell
   ``(floor(y), floor(x))``. Offspring that land off the grid are discarded. A cell
   is diseased when at least one offspring lands in it; a parent's own cell is not
   diseased unless an offspring lands there.

``sigma`` is the aggregation dial: a smaller ``sigma`` packs each cluster tighter.
Aggregation is measured, not asserted, with the Morisita index (Morisita, 1962).
"""

from __future__ import annotations

import numpy as np


class DiseaseField:
    """A square grid of true disease labels drawn from a Neyman-Scott process.

    ``labels[r, c]`` is 1 when cell ``(r, c)`` is diseased and 0 when it is healthy.
    Row ``r`` runs from 0 at the north edge to ``size - 1`` at the south edge, and
    column ``c`` from 0 at the west edge to ``size - 1`` at the east edge.

    The generator ``rng`` is the field's own stream. The first layout is drawn on
    construction; ``redraw()`` draws the next layout from the same stream.
    """

    def __init__(self, size: int, sigma: float, n_parents: float,
                 offspring_mean: float, rng: np.random.Generator):
        if int(size) < 1:
            raise ValueError(f"size must be at least 1, got {size}")
        if float(sigma) <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.size = int(size)
        self.sigma = float(sigma)
        self.n_parents = float(n_parents)
        self.offspring_mean = float(offspring_mean)
        self.rng = rng
        self.labels = self._draw()

    def redraw(self) -> np.ndarray:
        """Replace the layout with a new one from the field's own generator."""
        self.labels = self._draw()
        return self.labels

    @property
    def prevalence(self) -> float:
        """Share of cells that are diseased."""
        return float(self.labels.mean())

    def morisita_index(self, quadrat: int) -> float:
        """Morisita's index of dispersion over square quadrats of ``quadrat`` cells.

        See ``morisita_index`` below.
        """
        return morisita_index(self.labels, quadrat)

    # ------------------------------------------------------------ internals

    def _draw(self) -> np.ndarray:
        n = self.size
        n_foci = int(self.rng.poisson(self.n_parents))
        parents = self.rng.uniform(0.0, n, size=(n_foci, 2))
        counts = self.rng.poisson(self.offspring_mean, size=n_foci)
        origins = np.repeat(parents, counts, axis=0)
        points = origins + self.rng.normal(0.0, self.sigma, size=origins.shape)

        cells = np.floor(points).astype(int)
        inside = np.all((cells >= 0) & (cells < n), axis=1)
        labels = np.zeros((n, n), dtype=np.int8)
        labels[cells[inside, 0], cells[inside, 1]] = 1
        return labels


def morisita_index(labels: np.ndarray, quadrat: int) -> float:
    """Morisita's index of dispersion of the diseased cells (Morisita, 1962).

    The grid is cut into ``Q`` square quadrats of ``quadrat x quadrat`` cells. With
    ``x_i`` the number of diseased cells in quadrat ``i`` and ``N`` their total,

        I = Q * sum_i x_i (x_i - 1) / (N (N - 1))

    ``I`` is about 1 when diseased cells are scattered at random, above 1 when they
    are aggregated and below 1 when they are evenly spaced. With fewer than two
    diseased cells the index is undefined and NaN is returned. The quadrat size must
    divide the grid exactly, so every quadrat has the same area.
    """
    grid = np.asarray(labels)
    n_rows, n_cols = grid.shape
    q = int(quadrat)
    if q < 1 or n_rows % q or n_cols % q:
        raise ValueError(f"quadrat size {quadrat} does not divide the {n_rows}x{n_cols} grid")
    counts = grid.reshape(n_rows // q, q, n_cols // q, q).sum(axis=(1, 3)).astype(float)
    total = counts.sum()
    if total < 2:
        return float("nan")
    return float(counts.size * (counts * (counts - 1)).sum() / (total * (total - 1)))
