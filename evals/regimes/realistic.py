"""realistic: the corpus mix as real conversation traffic, users added until it breaks; goodput in req/s."""
from evals.loadgen import regime_measure as M, workload as W

FACT = (M.REAL_TRAFFIC + " over every corpus class, at a searched sitting rate",
        "goodput, good requests/s at that rate (`sittings_per_s` beside it)", "conversational")


def run(ctx: M.Ctx) -> dict:
    """The corpus mix as real conversation traffic at a searched sitting rate; headline: good requests/s at the highest
    rate whose requests meet the limits."""
    pool = ctx.pool(None)
    M.warmup(ctx, pool)
    m = ctx.arrival_model()
    build = lambda rate, dur: W.realistic(pool, rate, dur, ctx.seed, m)
    r = M.goodput_regime(ctx, "realistic", "goodput_req_per_s", build, ctx.conversational, m.turns_mean)
    return {**r, "sittings_per_s": r["value"], "value": r["summary"]["good_req_per_s"] if r["value"] else None}
