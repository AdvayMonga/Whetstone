"""offline: every record at once (MLPerf Offline); output tokens/s, no latency limit."""
import random

from evals.loadgen import regime_measure as M, workload as W
from evals.loadgen.runner import summarize

FACT = ("every record of every corpus class at once, closed loop with as many clients as records",
        "output tokens/s from the start to the last completion; no latency limit", "none")


def run(ctx: M.Ctx) -> dict:
    """Every record of the pool at once, closed loop with one client per record: output tokens/s, no latency limit."""
    pool = ctx.pool(None)
    M.warmup(ctx, pool)
    order = random.Random(ctx.seed).sample(pool, len(pool))
    rows, elapsed = ctx.run_closed(W.Once(order), len(order), None, procs=ctx.client_procs or 4)
    s = summarize(rows, ctx.conversational, elapsed)
    if s["valid"] and s["error"]:                  # a rejected record invalidates the run
        s = {**s, "valid": False, "invalid_reasons": [f"{s['error']} requests rejected"]}
    return M.result("offline", "output_tok_per_s", s["output_tok_per_s"] if s["valid"] else None, "higher", s)
