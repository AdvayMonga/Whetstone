"""One turn: one gap and the current best in, one candidate out. A way is how a candidate gets made."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from whetstone.agents.budget import Budget
from lab.loop.types import Candidate, Gap

Way = Callable[[Gap, Candidate, Path, Budget], "Candidate | None"]
KERNEL, CHANGE = "kernels", "change"


def way(layer: str) -> str:
    """The way for a gap in `layer`: KERNEL for the kernels layer, CHANGE for any other."""
    return KERNEL if layer == KERNEL else CHANGE


def turn(gap: Gap, best: Candidate, work: Path, budget: Budget, ways: dict[str, Way]) -> Candidate | None:
    """A candidate built on `best` in `work` by the gap's way, or None; the way charges its model dollars to `budget`."""
    return ways[way(gap.layer)](gap, best, work, budget)
