"""mixed_1: the mixed_1 trace, traffic switching kinds, at a growing multiple of its real rate."""
from evals.loadgen import regime_measure as M

from . import fact, replay

FACT = fact("mixed_1")


def run(ctx: M.Ctx) -> dict:
    return replay(ctx, "mixed_1")
