"""mixed_3: the mixed_3 trace, traffic switching kinds, at a growing multiple of its real rate."""
from evals.loadgen import regime_measure as M

from . import fact, replay

FACT = fact("mixed_3")


def run(ctx: M.Ctx) -> dict:
    return replay(ctx, "mixed_3")
