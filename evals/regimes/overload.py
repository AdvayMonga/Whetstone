"""overload: real conversation traffic at 2x the measured goodput; does it degrade honestly (explicit errors, no silent drops)."""
from evals.loadgen import regime_measure as M, workload as W
from evals.loadgen.runner import find_goodput, summarize

FACT = (M.REAL_TRAFFIC + " over every corpus class at 2x the sitting rate of its goodput; an explicit rejection "
        "(4xx/503) is allowed, a silent drop, truncated stream or no response makes the run invalid",
        "good requests/s at that load", "conversational")


def run(ctx: M.Ctx, factor: float = 2.0, rate: float | None = None) -> dict:
    """Real conversation traffic at `factor` x the sitting rate of its goodput (searched here unless `rate` is given).
    Valid only if every request either completes or is explicitly rejected."""
    pool = ctx.pool(None)
    M.warmup(ctx, pool)
    m = ctx.arrival_model()
    build = lambda r, dur: W.realistic(pool, r, dur, ctx.seed, m)
    settle = M.settle_s(build(ctx.min_requests / (ctx.probe_s * m.turns_mean), ctx.probe_s), ctx.conversational)

    def measure(r, final):                          # scored under steady load, as in goodput_regime
        duration = ctx.duration(r * m.turns_mean, final)
        rows = ctx.run_open(build(r, 2 * settle + duration))
        return summarize([x for x in rows if settle <= x.scheduled_s < settle + duration], ctx.conversational, duration)
    found = None
    if rate is None:
        found = find_goodput(lambda r: measure(r, False),
                             **ctx.search("overload", ctx.min_requests / (ctx.probe_s * m.turns_mean)))
        rate = found["goodput"]
    if rate is None:
        return M.result("overload", "good_req_per_s", None, "higher", found["probes"][-1] if found else None)
    s = measure(rate * factor, True)
    return M.result("overload", "good_req_per_s", s["good_req_per_s"], "higher", s, offered_sittings_per_s=rate * factor,
                    explicit_rejections=s["error"], base_goodput_sittings_per_s=rate, settle_s=settle,
                    **(M.bracket(found) if found else {}))
