"""bursty: the spike trace at a multiple of its request rate until it breaks; goodput as that multiple."""
from evals.loadgen import measure as M, workload as W
from evals.loadgen.runner import summarize

FACT = ("the spike trace open loop at a searched multiple of its real request rate over its own span, burst "
        "shape kept: each arrival is joined by that many more, spread over the gap to the next and drawn from the "
        "trace (tier min: its peak window)", "the highest multiple whose requests meet the limits", "conversational")


def run(ctx: M.Ctx) -> dict:
    """The spike trace at `speed` x its real request rate over its own span; below full, cropped to the peak window.
    With a workload file: its own requests at the times its log recorded, in place of the spike trace."""
    trace = ctx.pool("spike") if ctx.workload is None else W.replay(ctx.pool())
    if not trace:
        return {**M.result("bursty", "speedup", None, "higher", None),
                "invalid_reasons": ["the --workload file has no arrival times to replay (`lab traffic import` writes them)"]}
    M.warmup(ctx, trace)
    window = W.peak_window(trace) if ctx.tier != "full" else None

    def measure(speed, _final):                     # the trace is its own duration
        return summarize(ctx.run_open(W.scaled(trace, speed, window, ctx.seed)), ctx.conversational)
    speed, final, found = M.search_and_confirm(measure, ctx.search("bursty", 1.0))
    return M.result("bursty", "speedup", speed, "higher", final, **found,
                    good_req_per_s=final and final["good_req_per_s"])
