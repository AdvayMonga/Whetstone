"""long_prompt_short_output: long-context prompts, 64-token answers, real conversation timing; goodput in req/s."""
from evals.loadgen import regime_measure as M, workload as W

FACT = (M.REAL_TRAFFIC + " over long_context prompts, max_tokens 64", "goodput, good requests/s", "conversational")


def run(ctx: M.Ctx) -> dict:
    pool = ctx.pool("long_context")
    M.warmup(ctx, pool)
    m = ctx.arrival_model()
    build = lambda rate, dur: W.realistic(pool, rate, dur, ctx.seed, m, max_tokens=64)
    r = M.goodput_regime(ctx, "long_prompt_short_output", "goodput_req_per_s", build, ctx.conversational, m.turns_mean)
    return {**r, "sittings_per_s": r["value"], "value": r["summary"]["good_req_per_s"] if r["value"] else None}
