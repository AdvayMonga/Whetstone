"""vLLM's benchmarks/auto_tune default grid: the tuning a vLLM customer can run for free, the bar a config search has
to beat. `lab configs run --grid autotune` measures it with the search's own evaluator."""
from __future__ import annotations

import itertools

GRID = {"max-num-seqs": (128, 256), "max-num-batched-tokens": (512, 1024, 2048, 4096)}


def configs(base: dict) -> list[dict]:
    """Every grid point laid over `base`, the config served today."""
    return [{**base, **dict(zip(GRID, c))} for c in itertools.product(*GRID.values())]
