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
