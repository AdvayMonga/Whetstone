"""shared_prefix_multi_turn: conversations resending their history under one shared system prompt; goodput in sittings/s."""
from evals.loadgen import regime_measure as M, workload as W

FACT = (M.REAL_TRAFFIC + " over the corpus's conversations, every request under one shared system prompt",
        "goodput, good sittings/s", "conversational")


def run(ctx: M.Ctx) -> dict:
    """The pool's conversations as real traffic under one shared system prompt; every turn resends its history."""
    pool = ctx.pool(None)
    system = W.shared_system_prompt(seed=ctx.seed)
    M.warmup(ctx, pool)
    if ctx.corpus is None and ctx.workload is None:   # synthetic records have no histories: make two-turn ones
        pool = [{**r, "messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": "ok"},
                                   {"role": "user", "content": "go on"}]} for r in pool]
    pool = [r for r in pool if r.get("messages")]
    if not W.conversations(pool, 2):
        return {**M.result("shared_prefix_multi_turn", "goodput_sittings_per_s", None, "higher", None),
                "invalid_reasons": ["no multi-turn conversations in the workload"]}
    m = ctx.arrival_model()
    build = lambda rate, dur: W.realistic(pool, rate, dur, ctx.seed, m, system=system)
    return M.goodput_regime(ctx, "shared_prefix_multi_turn", "goodput_sittings_per_s", build, ctx.conversational,
                            m.turns_mean)
