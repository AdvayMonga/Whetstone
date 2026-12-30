"""saturated: closed-loop concurrency sweep; goodput in req/s and the throughput vs speed-per-user curve."""
import random

from evals.loadgen import regime_measure as M, workload as W
from evals.loadgen.runner import CONVERSATIONAL, INTERACTIVE, summarize

FACT = ("closed loop at doubling concurrency over every corpus class, then bisected between the last "
        "passing and the lowest failing level to the regime's noise band; each level's requests judged "
        "against the limits, the highest passing level rerun at full length; `curve` has every level's "
        "output tokens/s beside its 1 / median TPOT", "goodput, good requests/s", "conversational")


def run(ctx: M.Ctx, max_concurrency: int = 4096) -> dict:
    """Double concurrency, then bisect between the last passing and the lowest failing level; goodput = good req/s at
    the best passing level. `stopped` says why the sweep ended."""
    pool = ctx.pool(None)
    M.warmup(ctx, pool)
    order = random.Random(ctx.seed).sample(pool, len(pool))
    levels, best, misses = [], None, 0

    def probe(c):
        rows, elapsed = ctx.run_closed(W.Cycle(order, f"c{c}"), c, ctx.probe_s)
        levels.append({"concurrency": c, **summarize(rows, ctx.conversational, elapsed)})
        return levels[-1]
    c = int((ctx.hints.get("saturated") or {}).get("concurrency") or 1)
    s = probe(c)
    down = False
    while s["valid"] and not s["meets_limits"] and c > 1 and ctx.hints.get("saturated"):
        c, down = c // 2, True                     # halve until a level meets the limits
        s = probe(c)
    if s["valid"] and s["meets_limits"]:
        best = s
    else:
        misses = 1

    def double(c):                                 # the last step lands on the cap
        return c * 2 if c * 2 <= max_concurrency or c >= max_concurrency else max_concurrency

    c = double(c)
    while s["valid"] and not down and misses < 2 and c <= max_concurrency:   # down: the level above already failed
        s = probe(c)
        if not s["valid"]:
            break
        if s["meets_limits"] and (best is None or s["good_req_per_s"] > best["good_req_per_s"]):
            best, misses = s, 0
        elif not s["meets_limits"]:
            misses += 1
        c = double(c)
    stopped = ("invalid" if not s["valid"] else "max_concurrency" if c > max_concurrency and s["meets_limits"]
               else "resolved")
    tol = ctx.search("saturated", 1.0)["rel_tol"]
    while s["valid"]:                              # bisect between the best passing level and the next failing one
        lo = max((lv["concurrency"] for lv in levels if lv["meets_limits"]), default=None)
        hi = min((lv["concurrency"] for lv in levels if not lv["meets_limits"] and lo and lv["concurrency"] > lo),
                 default=None)
        if lo is None or hi is None or (hi - lo) / hi <= tol or hi - lo < 2:
            break
        s = probe((lo + hi) // 2)
    if not s["valid"]:
        stopped = "invalid"
    final, best = None, None
    passing = sorted((lv for lv in levels if lv["meets_limits"]), key=lambda lv: -lv["good_req_per_s"])
    for cand in passing[:3]:                       # confirm at full length
        rows, elapsed = ctx.run_closed(W.Cycle(order, f"f{cand['concurrency']}"), cand["concurrency"], ctx.final_s)
        final = summarize(rows, ctx.conversational, elapsed)
        if final["meets_limits"] or not final["valid"]:
            best = cand
            break
    ok = final is not None and final["meets_limits"] and final["valid"]
    return M.result("saturated", "goodput_req_per_s", final["good_req_per_s"] if ok else None, "higher",
                    final or (levels[-1] if levels else None), concurrency=best and best["concurrency"], levels=levels,
                    stopped=stopped, curve=curve(levels))


def curve(levels: list[dict]) -> list[dict]:
    """Each probed concurrency's throughput beside its speed per user (1 / median TPOT)."""
    return [{"concurrency": lv["concurrency"], "output_tok_per_s": lv.get("output_tok_per_s"),
             "tok_per_s_per_user": 1 / lv["tpot_p50_s"] if lv.get("tpot_p50_s") else None,
             "ttft_p50_s": lv.get("ttft_p50_s"), "meets_limits": lv["meets_limits"]}
            for lv in sorted(levels, key=lambda lv: lv["concurrency"])]


TARGETS = (1 / CONVERSATIONAL.tpot_s, 1 / INTERACTIVE.tpot_s)   # tok/s per user: 10 and 33.3


def frontier(curve: list[dict]) -> list[tuple[float, float]]:
    """The points of levels that met the limits that no other beats on both speed per user and throughput, fastest
    per user first: a level whose requests queued past the TTFT limit does not count, however fast its TPOT."""
    pts = sorted(((p["tok_per_s_per_user"], p["output_tok_per_s"]) for p in curve if p.get("meets_limits")
                  and p.get("tok_per_s_per_user") and p.get("output_tok_per_s") is not None), key=lambda p: (-p[0], -p[1]))
    out: list[tuple[float, float]] = []
    for u, t in pts:
        if not out or t > out[-1][1]:
            out.append((u, t))
    return out


def at(front: list[tuple[float, float]], speed: float) -> float | None:
    """Throughput at `speed` tok/s per user or faster, linear between frontier points; None when never that fast."""
    if not front or speed > front[0][0]:
        return None
    for (u0, t0), (u1, t1) in zip(front, front[1:]):
        if u1 <= speed <= u0:
            return t0 + (t1 - t0) * (u0 - speed) / (u0 - u1)
    return front[-1][1]


def score(curve: list[dict], gpus: int = 1, targets: tuple[float, ...] = TARGETS) -> dict[float, float | None]:
    """{target tok/s per user: output tok/s per GPU at that speed or faster}."""
    front = frontier(curve)
    return {s: (t / gpus if (t := at(front, s)) is not None else None) for s in targets}


def dominance(cand: list[dict], champ: list[dict], tol: float, targets: tuple[float, ...] = TARGETS) -> dict:
    """{ratios: {target: cand / champ throughput}, nowhere_worse: cand's frontier reaches every speed per user champ's
    does, with throughput >= champ's * (1 - tol) at each}."""
    a, b = frontier(cand or []), frontier(champ or [])
    sa, sb = score(cand or [], 1, targets), score(champ or [], 1, targets)
    ratios = {s: sa[s] / sb[s] if sa[s] is not None and sb[s] else None for s in targets}
    if not a or not b:
        return {"ratios": ratios, "nowhere_worse": bool(a) and not b}
    lo, hi = b[-1][0], b[0][0]
    xs = {lo, hi, *(u for u, _ in a + b if lo <= u <= hi)}     # both are linear between these: checking them suffices
    ok = all((t := at(a, x)) is not None and t >= at(b, x) * (1 - tol) for x in xs)
    return {"ratios": ratios, "nowhere_worse": ok}
