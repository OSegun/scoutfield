"""
The move set and the energy model.

The drone moves one cell at a time to any of its eight neighbours, diagonals included.
There is no "stay" action. Action ``k`` is ``MOVES[k]``, a ``(d_row, d_col)`` step, in
compass order starting north and turning clockwise. Row numbers grow southwards and
column numbers grow eastwards, so north is ``(-1, 0)`` and east is ``(0, 1)``.

Every step pays for one look (hover and image capture) plus the distance flown:

    cost = hover + translate * distance

where ``distance`` is 1 for a straight move, the square root of 2 for a diagonal one,
and 0 for a move that would leave the grid, which is refused: the drone stays where it
is and pays only the look. The costs are abstract energy units, not joules; their
values are in ``configs/ppo_field32.yaml`` under ``env.energy``.

An episode ends as soon as the remaining energy is no more than the cost of the dearest
move, so the budget is never overdrawn.

With the return reserve switched on (``env.energy.return_reserve``), the episode also ends
while the drone can still fly straight back to the start cell, and that flight is then
charged (``ReturnFlightReserve``).
"""

from __future__ import annotations

import math

#: The eight moves, as (d_row, d_col), indexed 0 to 7: N, NE, E, SE, S, SW, W, NW.
MOVES: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1),
)

#: Compass names of the moves, in the same order.
MOVE_NAMES: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def step_cost(distance: float, hover: float, translate: float) -> float:
    """Energy for one step that flies ``distance`` cells and then looks once."""
    return float(hover + translate * distance)


def dearest_move_cost(hover: float, translate: float) -> float:
    """The cost of the most expensive move, a diagonal: ``hover + translate * sqrt(2)``."""
    return step_cost(math.sqrt(2.0), hover, translate)


def is_exhausted(remaining: float, hover: float, translate: float) -> bool:
    """True when ``remaining`` energy could no longer pay for the dearest move."""
    return remaining <= dearest_move_cost(hover, translate)


class ReturnFlightReserve:
    """Keeps enough energy to fly straight back to the start cell, and prices that flight.

    The flight home is one straight line from the drone's cell to the start cell, flown
    without stopping to look, so it costs ``translate`` per cell of straight-line
    (Euclidean) distance and no look.

    The episode must end before the next step could leave too little for that flight.
    The next step costs at most the dearest move and can carry the drone up to the
    square root of 2 cells further from home, so the drone keeps flying only while

        remaining > dearest move + translate * (distance home + sqrt(2))

    that is, while the energy left covers the dearest move *and* the flight home from
    the farthest cell that move could reach. Checked after every step, this keeps
    ``remaining >= return_cost(position)`` at every position the drone reaches.

    This reserves the energy of a straight flight home in the model's abstract units.
    It is not a battery-management system: wind, climb, landing and battery behaviour
    are not modelled (docs/METHOD.md, "What the energy model leaves out").
    """

    def __init__(self, start: tuple[int, int], hover: float, translate: float):
        self.start = (int(start[0]), int(start[1]))
        self.hover = float(hover)
        self.translate = float(translate)

    def distance_home(self, pos: tuple[int, int]) -> float:
        """Straight-line distance in cells from ``pos`` to the start cell."""
        return math.hypot(pos[0] - self.start[0], pos[1] - self.start[1])

    def return_cost(self, pos: tuple[int, int]) -> float:
        """Energy of the straight flight home from ``pos``: ``translate * distance``."""
        return self.translate * self.distance_home(pos)

    def must_return(self, remaining: float, pos: tuple[int, int]) -> bool:
        """True when one more step could leave too little energy to fly home."""
        farthest = self.distance_home(pos) + math.sqrt(2.0)
        return remaining <= dearest_move_cost(self.hover, self.translate) \
            + self.translate * farthest
