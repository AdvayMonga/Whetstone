"""The regimes: each module has `run` and, for the load regimes, `FACT` (what it sends, what it reports, its limits)."""
from . import (agentx, bursty, cold_start, long_prompt_short_output, offline, overload, realistic, saturated,
               shared_prefix_multi_turn, short_prompt_long_output, single_stream, sustained)
from .elastic import mixed_1, mixed_2, mixed_3

_LOAD = (single_stream, saturated, realistic, bursty, long_prompt_short_output, short_prompt_long_output,
         shared_prefix_multi_turn, overload, offline, sustained, mixed_1, mixed_2, mixed_3, agentx)
REGIMES = {m.__name__.rsplit(".", 1)[1]: m.run for m in _LOAD}     # name -> run(ctx), the load regimes
FACTS = {m.__name__.rsplit(".", 1)[1]: m.FACT for m in _LOAD}

__all__ = ["REGIMES", "FACTS", "cold_start"]
