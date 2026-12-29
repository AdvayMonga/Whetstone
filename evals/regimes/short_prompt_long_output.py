"""short_prompt_long_output: short prompts, answers up to 1024 tokens, Poisson arrivals; goodput in req/s."""
from evals.loadgen import regime_measure as M, workload as W

SHORT_PROMPT_TOKENS = 512
LONG_ANSWER = "\n\nAnswer in depth, with explanation and examples."

FACT = (f"Poisson arrivals of prompts of at most {SHORT_PROMPT_TOKENS} tokens asking for an in-depth answer, "
        "max_tokens 1024", "goodput, good requests/s", "conversational")


def run(ctx: M.Ctx) -> dict:
    allp = ctx.pool(None)
    pool = [r for r in allp if (r.get("build_prompt_tokens") or 0) <= SHORT_PROMPT_TOKENS and not r.get("messages")]
    pool = pool or sorted(allp, key=lambda r: r.get("build_prompt_tokens") or 0)[: max(1, len(allp) // 4)]
    M.warmup(ctx, pool)
    build = lambda rate, dur: W.poisson(pool, rate, dur, ctx.seed, max_tokens=1024, suffix=LONG_ANSWER)
    return M.goodput_regime(ctx, "short_prompt_long_output", "goodput_req_per_s", build, ctx.conversational)
