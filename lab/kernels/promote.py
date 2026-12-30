"""Promotion, for the evolutionary search and the agents alike: which programs are re-timed at the end, and why one
is passed over."""
from __future__ import annotations

from lab.kernels.kernel_eval_tiers import WINNER, Evaluator

DETECTOR = "claude-opus-5-5"
TIMING_SHAPES = 8
RETIME = 4                   # top programs re-judged 3x; the highest median is promoted


def exclude(evaluator: Evaluator, gaming):
    """`exclude` for retime: why a program is passed over at promotion (it fails the full check on 20 seeds, or the
    detector flags it), or None."""
    def check(code: str, row: dict) -> str | None:
        why = evaluator.fails(code, WINNER)
        return f"failed the winner's check: {why}" if why else gaming(code, row) if gaming else None
    return check


def stations(task, sets: dict) -> list[str]:
    """A region's station names (from its shapes file, else from the engine here), for the libraries block; none for
    another task."""
    if not task.name.startswith("region:"):
        return []
    if sets.get("stations"):
        return list(sets["stations"])
    from lab.kernels.tasks import regions
    from lab.profile.capture import STEP
    try:
        eng = regions.load_engine()
        if task.name == STEP:
            return [s.name for s in regions.engine_stations(eng, eng.step)]
        first, last = task.name.split(":")[1:3]
        return [s.name for s in regions.span(regions.engine_stations(eng, eng.which(first)), first, last)]
    except Exception:                            # noqa: BLE001  no engine here: the block shows what it can, nothing
        return []
