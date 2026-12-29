"""single_stream: one user at a time; p99 time per output token."""
import random

from evals.loadgen import regime_measure as M, workload as W
from evals.loadgen.runner import summarize

FACT = ("one request at a time (closed loop, concurrency 1) on steady_interactive prompts, for the "
        "tier's final length and at least `min_requests` requests, never past 4x the final length",
        "p99 time per output token, seconds", "interactive")


def run(ctx: M.Ctx) -> dict:
    pool = ctx.pool("steady_interactive")
    M.warmup(ctx, pool)
    order = random.Random(ctx.seed).sample(pool, len(pool))
    rows, elapsed = ctx.run_closed(W.Cycle(order), 1, ctx.final_s, min_requests=ctx.min_requests,
                                   max_s=ctx.final_s * M.MAX_STRETCH)
    s = summarize(rows, ctx.interactive, elapsed)
    return M.result("single_stream", "tpot_p99_s", s["tpot_p99_s"], "lower", s, ttft_p99_s=s["ttft_p99_s"])
