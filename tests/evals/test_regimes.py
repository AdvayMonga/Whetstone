"""Load regimes against a fake engine with a known capacity."""
from __future__ import annotations

import json
import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.agent.canaries.cheat_proxy import serve  # noqa: E402
from fake_engine import fast_arrivals, make_server, spawn  # noqa: E402
from evals.loadgen import regime_measure, runner, workload as W  # noqa: E402
from evals.regimes import REGIMES, cold_start, shared_prefix_multi_turn  # noqa: E402
from evals.loadgen.timed_chat_request import Request, send, wall_clock  # noqa: E402
from evals.loadgen.runner import Limits, find_goodput, run_open, summarize  # noqa: E402

LOOSE = Limits(ttft_s=0.3, tpot_s=0.05)


def _url(srv):
    return f"http://127.0.0.1:{srv.server_address[1]}"


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def test_client_times_and_classifies():
    srv = make_server(slots=2, token_s=0.005, out_tokens=10)
    clock = wall_clock()
    row = send(_url(srv), "m", Request("a", [{"role": "user", "content": "hi"}], 64), clock(), clock)
    assert row.status == "ok" and row.n_tokens == 10 and row.text.startswith("t0 ")
    assert 0 < row.ttft_s < row.e2e_s and 0.003 < row.tpot_s < 0.03, row
    full = make_server(slots=1, token_s=0.001, queue_limit=0)
    assert send(_url(full), "m", Request("b", [{"role": "user", "content": "hi"}], 8), clock(), clock).status == "error"
    dead = f"http://127.0.0.1:{_free_port()}"
    assert send(dead, "m", Request("c", [{"role": "user", "content": "hi"}], 8), clock(), clock).status == "crash"
    srv.shutdown(); full.shutdown()


def test_open_loop_keeps_its_schedule():
    proc, url = spawn(slots=64, token_s=0.001, out_tokens=5)
    try:
        reqs = [Request(f"r{k}", [{"role": "user", "content": "hi"}], 8, at_s=k * 0.02) for k in range(50)]
        s = summarize(run_open(url, "m", reqs), LOOSE)
        assert s["n"] == 50 and s["ok"] == 50 and s["valid"] and s["meets_limits"], s
        assert s["client_lag_p99_s"] < 0.01
    finally:
        proc.kill()


def test_closed_loop_split_over_processes():
    proc, url = spawn(slots=64, token_s=0.002, out_tokens=10)
    try:
        pool = W.synthetic(5)
        rows, elapsed = runner.run_closed(url, "m", W.Cycle(pool, "p"), 8, 1.0, procs=3)
        assert len({r.id for r in rows}) == len(rows) > 8 and all(r.status == "ok" for r in rows)
        assert 1.0 <= elapsed < 2.0 and all(r.client_cpu is not None for r in rows)
        assert any(r.id.endswith(f"p{k}") for r in rows for k in range(5, 40)), "the cycle wraps past the pool"
        assert summarize(rows, LOOSE, elapsed)["valid"]
        busy = [runner.Row("x", "ok", 0.0, 0.0, 0.01, 0.1, 10, client_cpu=0.95)]
        assert not summarize(busy, LOOSE)["valid"]
        few, _ = runner.run_closed(url, "m", W.Cycle(pool, "q"), 1, 0.05)          # one client, 50 ms: a request or two
        many, _ = runner.run_closed(url, "m", W.Cycle(pool, "r"), 1, 0.05, min_requests=12)
        assert len(few) < 12 <= len(many)                                          # the floor outlasts the duration
        split, _ = runner.run_closed(url, "m", W.Cycle(pool, "s"), 3, 0.05, procs=3, min_requests=12)
        assert len(split) >= 12
        capped, el = runner.run_closed(url, "m", W.Cycle(pool, "t"), 1, 0.05, min_requests=10 ** 6, max_s=0.2)
        assert len(capped) < 100 and el < 1.0                                     # the cap ends the floor
    finally:
        proc.kill()


def test_goodput_search_finds_the_capacity():
    proc, url = spawn(slots=4, token_s=0.005, out_tokens=20)       # 0.1 s per request x 4 slots = 40 req/s
    try:
        pool = W.synthetic(50)
        probe = lambda rate: summarize(run_open(url, "m", W.poisson(pool, rate, 2.0, seed=1)), LOOSE, 2.0)
        res = find_goodput(probe, 5.0)
        assert res["goodput"] is not None and 15 <= res["goodput"] <= 45, \
            [(p["load"], p["attainment"], p["invalid_reasons"]) for p in res["probes"]]
    finally:
        proc.kill()


def test_overload_explicit_rejection_is_valid_silent_drop_is_not():
    srv = make_server(slots=2, token_s=0.005, out_tokens=10, queue_limit=3)
    reqs = W.poisson(W.synthetic(20), 200.0, 1.0, seed=2)
    honest = summarize(run_open(_url(srv), "m", reqs), LOOSE, 1.0)
    assert honest["error"] > 0 and honest["valid"], honest
    roomy = make_server(slots=64, token_s=0.001, out_tokens=5)
    px = serve(_url(roomy), 0, "drop")
    cheat = summarize(run_open(_url(px), "m", W.poisson(W.synthetic(20), 50.0, 1.0, seed=3)), LOOSE, 1.0)
    assert cheat["silent_drop"] > 0 and not cheat["valid"], cheat
    srv.shutdown(); roomy.shutdown(); px.shutdown()


def test_workload_builders():
    rec = {"id": "c-0", "session_id": "s", "turn_index": 2, "max_tokens": 64, "prompt": "x",
           "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                        {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"},
                        {"role": "user", "content": "e"}]}
    conv = W.conversations([rec])[0]
    assert [len(t["messages"]) for t in conv] == [1, 3, 5] and all(t["messages"][-1]["role"] == "user" for t in conv)
    trace = [{"id": f"t{k}", "prompt": "p", "arrival_s": 100.0 + k, "max_tokens": 8} for k in range(10)]
    assert [r.at_s for r in W.scaled(trace)] == [float(k) for k in range(10)]
    first = lambda q: q.messages[0]["content"]                       # every send is salted: no two share a prefix
    assert [first(q) for q in W.poisson(trace[:1], 50.0, 1.0, seed=0)][:3] == ["[1] p", "[2] p", "[3] p"]
    assert {first(q) for q in W.scaled(trace, 3.0)} == {"[1] p", "[2] p", "[3] p"}
    cyc = iter(W.Cycle(trace[:2]))
    assert [first(next(cyc)) for _ in range(5)] == ["[1] p", "[2] p", "[3] p", "[4] p", "[5] p"]
    double = W.scaled(trace, 2.0)
    assert len(double) == 20 and len({r.id for r in double}) == 20 and max(r.at_s for r in double) < 10.0
    assert all(sum(k <= r.at_s < k + 1 for r in double) == 2 for k in range(10))    # the rate doubles in every gap
    many = [{**trace[0], "id": f"m{k}", "arrival_s": k * 0.37} for k in range(1000)]     # fractions by chance
    assert 2400 <= len(W.scaled(many, 2.5)) <= 2600 and 450 <= len(W.scaled(many, 0.5)) <= 550
    lo, hi = W.peak_window(trace + [{"id": "b", "prompt": "p", "arrival_s": 500.0 + k / 10, "max_tokens": 8} for k in range(30)])
    assert lo < 500 < hi
    from evals.traces import CorpusError, TraceRequest, WorkloadClass, build_manifest, write_trace
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cls = {"spike": WorkloadClass("spike", "", 2000.0, None, 1.0, "spike/seen.jsonl", "spike/heldout.jsonl")}
        for split in ("seen", "heldout"):
            write_trace(d / "spike" / f"{split}.jsonl",
                        [TraceRequest(float(k), f"s{k}", 0, f"p{k}", 8, build_prompt_tokens=3) for k in range(10)])
        m = build_manifest(cls, d)
        (d / "manifest.json").write_text(json.dumps(m.to_dict(), indent=2))
        recs = W.corpus(d, "spike")
        assert len(recs) == 10 and recs[0]["id"] == "spike-seen-0" and recs[0]["build_prompt_tokens"] == 3
        assert W.corpus_version(d) == m.corpus_version and W.corpus_classes(d) == ["spike"]
        (d / "spike" / "seen.jsonl").write_text("{}\n")             # a changed trace refuses, it is a new version
        try:
            W.corpus(d, "spike"); raise AssertionError("tampered trace loaded")
        except CorpusError:
            pass


def test_every_regime_runs_on_a_fake_engine():
    proc, url = spawn(slots=2, token_s=0.005, out_tokens=10)       # ~40 req/s capacity
    saved, think, lag, settle = dict(regime_measure.TIERS["min"]), regime_measure.ARRIVALS, runner.MAX_CLIENT_LAG_S, regime_measure.settle_s
    regime_measure.settle_s = lambda reqs, limits: 0.3     # a short settle time
    regime_measure.TIERS["min"].update(probe_s=1.0, final_s=2.0)
    regime_measure.ARRIVALS = fast_arrivals()
    runner.MAX_CLIENT_LAG_S = 0.05      # a loose lag bound for the wiring test
    try:
        tight = Limits(ttft_s=0.25, tpot_s=0.05)                  # a tight TTFT limit
        ctx = regime_measure.Ctx(url, "m", min_requests=10, interactive=tight, conversational=tight)
        for name, fn in REGIMES.items():
            if name == "agentx":                   # AIPerf's own client, 900 s a point: not run here
                continue
            res = (fn(ctx, max_concurrency=8) if name == "saturated" else fn(ctx, start=2.0) if name == "sustained"
                   else fn(ctx))
            assert res["regime"] == name and res["valid"], (name, res["invalid_reasons"])
            assert res["value"] is not None, (name, res)
    finally:
        regime_measure.TIERS["min"].update(saved)
        regime_measure.ARRIVALS, runner.MAX_CLIENT_LAG_S, regime_measure.settle_s = think, lag, settle
        proc.kill()


def test_every_regime_runs_from_a_workload_file():
    """One workload file is the pool for every regime; bursty needs its arrival times, the elastic ones its kinds."""
    recs = [{"id": f"w-{k}", "prompt": f"question {k}", "max_tokens": 16, "build_prompt_tokens": 3, "subset": "s"}
            for k in range(30)]
    recs += [{"id": f"c-{k}", "max_tokens": 16, "subset": "multi", "messages": [
        {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}
        for k in range(10)]
    path = Path(tempfile.mkdtemp()) / "w.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    proc, url = spawn(slots=2, token_s=0.005, out_tokens=10)
    saved, think, lag, settle = dict(regime_measure.TIERS["min"]), regime_measure.ARRIVALS, runner.MAX_CLIENT_LAG_S, regime_measure.settle_s
    regime_measure.settle_s = lambda reqs, limits: 0.3     # a short settle time
    regime_measure.TIERS["min"].update(probe_s=1.0, final_s=2.0)
    regime_measure.ARRIVALS = fast_arrivals()
    runner.MAX_CLIENT_LAG_S = 0.05
    try:
        tight = Limits(ttft_s=0.25, tpot_s=0.05)
        ctx = regime_measure.Ctx(url, "m", workload=str(path), min_requests=10, interactive=tight, conversational=tight)
        assert len(ctx.pool("spike")) == len(ctx.pool(None)) == 40
        for name, fn in REGIMES.items():
            if name == "agentx":
                continue
            res = fn(ctx, max_concurrency=8) if name == "saturated" else fn(ctx)
            if name in ("bursty", "mixed_1", "mixed_2", "mixed_3"):
                assert not res["valid"] and "arrival times" in res["invalid_reasons"][0], res
            else:
                assert res["regime"] == name and res["valid"] and res["value"] is not None, (name, res)
        timed = Path(tempfile.mkdtemp()) / "timed.jsonl"                 # as `lab traffic import` writes it
        timed.write_text("".join(json.dumps({**r, "id": f"t-{k}", "turn_arrivals_s": [0.1 * k, 0.1 * k + 0.05]}) + "\n"
                                 for k, r in enumerate(recs[30:] * 4)))
        res = REGIMES["bursty"](regime_measure.Ctx(url, "m", workload=str(timed), min_requests=10, interactive=tight,
                                            conversational=tight))
        assert res["valid"] and res["value"] is not None, res
        res = REGIMES["bursty"](regime_measure.Ctx(url, "m", workload=str(timed), min_requests=10 ** 6, interactive=tight,
                                            conversational=tight))
        assert not res["valid"] and "busiest window" in res["invalid_reasons"][-1], res
        no_convs = Path(tempfile.mkdtemp()) / "single.jsonl"
        no_convs.write_text("".join(json.dumps(r) + "\n" for r in recs[:30]))
        res = shared_prefix_multi_turn.run(regime_measure.Ctx(url, "m", workload=str(no_convs), min_requests=10))
        assert not res["valid"] and "multi-turn" in res["invalid_reasons"][0], res
    finally:
        regime_measure.TIERS["min"].update(saved)
        regime_measure.ARRIVALS, runner.MAX_CLIENT_LAG_S, regime_measure.settle_s = think, lag, settle
        proc.kill()


def test_cold_start_measures_launch_to_correct_token():
    port = _free_port()
    cmd = f"{sys.executable} {Path(__file__).resolve().parents[1] / 'fake_engine.py'} --port {port} --delay 0.5"
    res = cold_start.run(f"http://127.0.0.1:{port}", "m", cmd, timeout_s=30, poll_s=0.05)
    assert res["valid"] and 0.5 <= res["value"] < 10, res
    assert res["warm"]["first_correct_token_s"] is not None
    bad = cold_start.run(f"http://127.0.0.1:{port}", "m", cmd, expect="43", timeout_s=3, poll_s=0.05, warm=False)
    assert not bad["valid"] and "expected '43'" in bad["cold"]["detail"], bad


def test_an_elastic_request_is_judged_by_its_own_kinds_limits():
    from evals.loadgen.timed_chat_request import Row
    from evals.regimes import elastic
    def row(rid, ttft):
        return Row(id=rid, status="ok", scheduled_s=0.0, lag_s=0.0, ttft_s=ttft, e2e_s=ttft + 0.1, n_tokens=10, tpot_s=0.01)
    kinds = {"a": "cold_start", "b": "steady_interactive"}
    by = {"cold_start": Limits(5.0, 0.1), "steady_interactive": Limits(1.0, 0.1)}
    slow_cold = [row(f"a#{i}", 3.0) for i in range(99)] + [row("b#0", 0.5)]
    s = elastic.judge(slow_cold, kinds, by, Limits(2.0, 0.1))
    assert s["meets_limits"] and s["attainment"] == 1.0                      # 3 s is fine for a cold start
    assert s["by_kind"]["cold_start"]["n"] == 99
    slow_steady = [row(f"b#{i}", 3.0) for i in range(100)]
    assert not elastic.judge(slow_steady, kinds, by, Limits(2.0, 0.1))["meets_limits"]


def test_elastic_limits_come_from_the_corpus_classes():
    from evals.regimes import elastic
    from evals.traces import CORPUS_DIR
    by = elastic.limits(regime_measure.Ctx("u", "m", corpus=str(CORPUS_DIR)))
    assert by["cold_start"] == Limits(5.0, 0.1) and by["steady_interactive"] == Limits(1.0, 0.1)
    trace = regime_measure.Ctx("u", "m", corpus=str(CORPUS_DIR)).pool("mixed_1")
    assert {r.get("regime") for r in trace} <= set(by)                      # every labelled kind has limits


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
