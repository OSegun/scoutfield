"""
How each planner is drawn and named, in every figure and in the demonstration.

One planner keeps one colour, one marker and one line style everywhere, so a reader
who learns them in one figure can read every other. The colours are the Okabe-Ito
palette (Okabe & Ito, 2008), chosen to stay distinct under the common forms of colour
blindness; the markers and line styles keep the planners apart when a page is printed
in greyscale, where colour alone would not.

Display names are what a reader sees. The keys (``lawnmower``, ``greedy_entropy``,
...) are the names in the data files and never appear in a legend.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlannerStyle:
    """Display name and drawing style of one planner."""

    name: str
    colour: str
    marker: str
    linestyle: str


#: In legend order: the reference first, then the planners, then the floor.
PLANNER_STYLES: dict[str, PlannerStyle] = {
    "oracle": PlannerStyle("Oracle (greedy, sees the field)", "#000000", "s", "--"),
    "lawnmower": PlannerStyle("Lawnmower", "#E69F00", "o", "-"),
    "ppo": PlannerStyle("PPO", "#0072B2", "D", "-"),
    "greedy_entropy": PlannerStyle("GreedyEntropy", "#009E73", "^", "-"),
    "random": PlannerStyle("Random", "#999999", "v", ":"),
}

#: Drawing style for a planner key not listed above, so a new planner still draws.
FALLBACK = PlannerStyle("", "#6B7A6B", "x", "-.")


def style(agent: str) -> PlannerStyle:
    """The planner's style; an unknown key gets the fallback, named after itself."""
    known = PLANNER_STYLES.get(agent)
    if known is not None:
        return known
    return PlannerStyle(agent, FALLBACK.colour, FALLBACK.marker, FALLBACK.linestyle)


def display_name(agent: str) -> str:
    """The name a reader sees for a planner key."""
    return style(agent).name


def ordered(agents) -> list[str]:
    """Planner keys in legend order: listed planners first, any others after, sorted."""
    agents = list(agents)
    listed = [a for a in PLANNER_STYLES if a in agents]
    return listed + sorted(a for a in agents if a not in PLANNER_STYLES)


def legend_label(agent: str, n_runs: int | None = None, per: str = "") -> str:
    """Display name with the number of runs behind each point, for example
    ``"PPO (45 runs)"`` or ``"PPO (5 runs per tau)"``."""
    name = display_name(agent)
    if n_runs is None:
        return name
    suffix = f" {per}" if per else ""
    return f"{name} ({int(n_runs)} run{'s' if int(n_runs) != 1 else ''}{suffix})"


def line_kwargs(agent: str) -> dict:
    """Keyword arguments for ``Axes.plot`` or ``Axes.errorbar`` for this planner."""
    s = style(agent)
    return {"color": s.colour, "marker": s.marker, "linestyle": s.linestyle,
            "markersize": 5 if s.marker != "D" else 4.5, "linewidth": 1.4}
