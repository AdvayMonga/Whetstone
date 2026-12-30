"""Elastic regimes: a real 20-minute window whose traffic switches kinds, each request judged by its own kind's limits."""
from pathlib import Path

from evals.loadgen import regime_measure as M, workload as W
from evals.loadgen.runner import ATTAINMENT, Limits, summarize


def fact(cls: str) -> tuple:
    return (f"the {cls} trace (20 real minutes crossing idle restarts, bursts and steady traffic) open loop at a searched "
            "multiple of its real request rate, shape kept as in bursty (tier min: its peak window); each request "
            "judged by the limits of the kind it is labelled with",
            "the highest multiple at which >= 99% of requests meet their own kind's limits",
            "per kind: TTFT cold_start 5 s, spike 2 s, steady_interactive 1 s; TPOT 100 ms")


def limits(ctx: M.Ctx) -> dict:
    """Each kind's limits from the corpus classes: its TTFT SLO, its TPOT SLO or else the conversational one."""
    from evals.traces import load_manifest
    if ctx.corpus is None:
        return {}
    tpot = ctx.conversational.tpot_s
    return {k: Limits(c.slo_ttft_ms / 1e3, c.slo_tpot_ms / 1e3 if c.slo_tpot_ms else tpot)
            for k, c in load_manifest(Path(ctx.corpus)).classes.items() if c.slo_ttft_ms}


def judge(rows: list, kinds: dict, by: dict, default: Limits) -> dict:
    """`summarize` over every row, with attainment, meets_limits and good_req_per_s from each row's kind's limits.
    `kinds` maps a record id to its kind; a row's id is its record's id, then `#`."""
    s = summarize(rows, default)
    groups = {}
    for r in rows:
        groups.setdefault(kinds.get(r.id.split("#")[0]), []).append(r)
    per = {k or "unlabelled": summarize(g, by.get(k, default)) for k, g in groups.items()}
    good = sum(p["attainment"] * p["n"] for p in per.values())
    return {**s, "attainment": good / s["n"] if s["n"] else 0.0,
            "meets_limits": bool(s["n"]) and good / s["n"] >= ATTAINMENT,
            "good_req_per_s": good / s["elapsed_s"] if s["elapsed_s"] else 0.0,
            "limits": {k: p["limits"] for k, p in per.items()},
            "by_kind": {k: {"n": p["n"], "attainment": p["attainment"], "limits": p["limits"]} for k, p in per.items()}}


def replay(ctx: M.Ctx, cls: str) -> dict:
    """The `cls` trace at `speed` x its real request rate; below full, cropped to the peak window."""
    if ctx.workload is not None:
        return {**M.result(cls, "speedup", None, "higher", None),
                "invalid_reasons": ["a --workload file has no traffic kinds to judge by; bursty replays its arrival times"]}
    trace = ctx.pool(cls)
    M.warmup(ctx, trace)
    window = W.peak_window(trace) if ctx.tier != "full" else None
    by, kinds = limits(ctx), {r["id"]: r.get("regime") for r in trace}

    def measure(speed, _final):                     # the trace is its own duration
        return judge(ctx.run_open(W.scaled(trace, speed, window, ctx.seed)), kinds, by, ctx.conversational)
    speed, final, found = M.search_and_confirm(measure, ctx.search(cls, 1.0))
    return M.result(cls, "speedup", speed, "higher", final, **found, good_req_per_s=final and final["good_req_per_s"])
