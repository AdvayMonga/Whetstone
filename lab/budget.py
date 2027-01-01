"""The GPU rate a run is charged at."""

from __future__ import annotations

import os


def gpu_rate() -> tuple[float, bool]:
    """(USD per GPU-hour, known): WHETSTONE_GPU_USD_PER_HOUR, else the target's [cost] gpu_usd_per_hour, else (0, False)."""
    raw = os.environ.get("WHETSTONE_GPU_USD_PER_HOUR")
    if raw is None:
        from evals.targets import target_spec
        raw = (target_spec.load().raw.get("cost") or {}).get("gpu_usd_per_hour")
    if raw is None:
        return 0.0, False
    rate = float(raw)
    if rate < 0:
        raise ValueError("the GPU rate is never negative")
    return rate, True
