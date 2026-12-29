"""bursty: the spike trace at a multiple of its request rate until it breaks; goodput as that multiple."""
from evals.loadgen import regime_measure as M, workload as W
from evals.loadgen.runner import summarize

FACT = ("the spike trace open loop at a searched multiple of its real request rate over its own span, burst "
        "shape kept: each arrival is joined by that many more, spread over the gap to the next and drawn from the "
        "trace (tier min: its peak window)", "the highest multiple whose requests meet the limits", "conversational")


def run(ctx: M.Ctx) -> dict:
    """The spike trace at `speed` x its real request rate over its own span; below full, cropped to the peak window.
    With a workload file: the busiest 3 minutes of its log (10 at full), each request at its recorded time and
    whole conversations added for more speed; invalid when that held fewer than `min_requests`."""
    log = ctx.workload is not None
    trace = W.replay(ctx.pool()) if log else ctx.pool("spike")
    if not trace:
        return {**M.result("bursty", "speedup", None, "higher", None),
                "invalid_reasons": ["the --workload file has no arrival times to replay (`lab traffic import` writes them)"]}
    M.warmup(ctx, trace)
    full = ctx.tier == "full"
    window = W.peak_window(trace, 600.0 if full else 180.0) if log or not full else None

    def measure(speed, _final):                     # the trace is its own duration
        reqs = W.replayed(trace, speed, window, ctx.seed) if log else W.scaled(trace, speed, window, ctx.seed)
        return summarize(ctx.run_open(reqs), ctx.conversational)
    speed, final, found = M.search_and_confirm(measure, ctx.search("bursty", 1.0))
    res = M.result("bursty", "speedup", speed, "higher", final, **found,
                   good_req_per_s=final and final["good_req_per_s"])
    if log and final and final["n"] < ctx.min_requests:
        res.update(valid=False, invalid_reasons=res["invalid_reasons"] + [
            f"the log's busiest window held {final['n']} requests at this speed; {ctx.min_requests} are needed"])
    return res
