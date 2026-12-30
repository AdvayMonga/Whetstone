"""mixed_2: the mixed_2 trace, traffic switching kinds, at a growing multiple of its real rate."""
from evals.loadgen import regime_measure as M

from . import fact, replay

FACT = fact("mixed_2")


def run(ctx: M.Ctx) -> dict:
    return replay(ctx, "mixed_2")
