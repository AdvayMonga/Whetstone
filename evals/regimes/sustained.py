"""sustained: closed loop at a searched concurrency; goodput in req/s at the highest concurrency meeting the limits."""
import random

from evals.loadgen import regime_measure as M, workload as W
from evals.loadgen.runner import summarize

FACT = ("closed loop over every corpus class at a searched number of clients; each level scores the requests sent "
        "in a window after a lead-in (the clients' opening requests land at once) and before a tail (the scored "
        "requests finish under the same load)", "goodput, good requests/s", "conversational")


def run(ctx: M.Ctx, start: float = 64.0) -> dict:
    """Search the concurrency up and down from `start`; goodput = good req/s at the highest level meeting the limits."""
    pool = ctx.pool(None)
    M.warmup(ctx, pool)
    order = random.Random(ctx.seed).sample(pool, len(pool))
    lead, tail = ctx.probe_s, ctx.final_s

    def measure(c, final):
        window = ctx.final_s if final else ctx.probe_s
        rows, _ = ctx.run_closed(W.Cycle(order, f"s{round(c)}"), round(c), lead + window + tail,
                                 procs=ctx.client_procs or 4)
        return summarize([r for r in rows if lead <= r.scheduled_s < lead + window], ctx.conversational, window)
    load, final, found = M.search_and_confirm(measure, ctx.search("sustained", start))
    return M.result("sustained", "goodput_req_per_s", final["good_req_per_s"] if load else None, "higher", final,
                    concurrency=load and round(load), **found)
