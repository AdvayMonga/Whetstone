"""A customer's request log as a workload: conversations from sessions, the timing as an arrivals model, and the
records replayed turn by turn."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evals.loadgen import logs  # noqa: E402
from evals.loadgen import workload as W  # noqa: E402
from evals.loadgen.arrivals import Model, cut  # noqa: E402

SYSTEM = {"role": "system", "content": "You are an agent."}
TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]


def agent_session(sid: str, t0: float, steps: int) -> list[dict]:
    """An agent session: one user task, then tool calls and results, each request resending the history."""
    msgs, out = [SYSTEM, {"role": "user", "content": f"task {sid}"}], []
    for k in range(steps):
        out.append({"time": t0 + 5 * k, "session_id": sid, "messages": list(msgs), "tools": TOOLS, "max_tokens": 512,
                    "output_tokens": 40 + k})
        msgs += [{"role": "assistant", "content": f"call {k}"}, {"role": "tool", "content": f"result {k}"}]
    return out


def write_log(tmp_path, rows) -> object:
    p = tmp_path / "log.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_a_session_is_one_conversation_until_its_history_is_rewritten():
    s = agent_session("a", 0.0, 3)
    rewritten = {**s[-1], "time": 20.0, "messages": [SYSTEM, {"role": "user", "content": "summary"}]}
    convs = logs.conversations(s + [rewritten])
    assert [len(c) for c in convs] == [3, 1]
    rec = logs.record(convs[0], 0)
    assert rec["turn_ends"] == [2, 4, 6] and rec["expected_turn_output_tokens"] == [40, 41, 42]
    assert rec["tools"] == TOOLS and rec["messages"] == s[-1]["messages"]
    assert rec["turn_arrivals_s"] == [0.0, 5.0, 10.0] and logs.record(convs[1], 1, t0=5.0)["turn_arrivals_s"] == [15.0]


def test_import_writes_a_workload_and_a_timing_model_the_regimes_replay(tmp_path):
    rows = [r for k in range(20) for r in agent_session(f"s{k}", 60.0 * k, 4)]
    rows.append({"time": "1970-01-01T00:30:00Z", "messages": [{"role": "user", "content": "one-off"}]})
    out = tmp_path / "traffic"
    summary = logs.build(write_log(tmp_path, rows), out)
    assert summary["requests"] == 81 and summary["conversations"] == 21 and summary["turns_mean"] == 3.86
    pool = W.workload_file(out / "requests.jsonl")
    model = Model.load(out / "arrivals.json")
    assert model.turns_mean == pytest.approx(81 / 21)
    reqs = W.realistic(pool, rate=1.0, duration_s=600.0, seed=0, model=model)
    agent = [q for q in reqs if q.tools]
    assert agent and all(q.ignore_eos and q.max_tokens in (40, 41, 42, 43) for q in agent)
    assert {len(q.messages) for q in agent} <= {2, 4, 6, 8}            # turn j resends the history to its end
    assert any(not q.tools and q.messages[-1]["content"].endswith("one-off") for q in reqs)
    trace = W.replay(pool)                                             # every logged request at its own time
    assert len(trace) == 81 and [r["arrival_s"] for r in trace[:5]] == [0.0, 5.0, 10.0, 15.0, 60.0]
    assert [len(r["messages"]) for r in trace[:4]] == [2, 4, 6, 8] and trace[1]["expected_output_tokens"] == 41
    sent = W.replayed(trace, 1.0, (0.0, 1e9))
    assert len(sent) == 81 and sent[0].at_s == 0.0 and sent[-1].at_s == 1800.0 and W.replay([{"id": "x"}]) == []
    assert len(W.replayed(trace, 1.0, (0.0, 120.0))) == 8              # the window's requests only


def test_a_replay_sped_up_adds_whole_conversations_that_share_their_history():
    convs = logs.conversations([r for k in range(10) for r in agent_session(f"s{k}", 60.0 * k, 4)])
    trace = W.replay([logs.record(c, k) for k, c in enumerate(convs)])
    sent = W.replayed(trace, 2.5, (0.0, 1e9), seed=1)
    by = {}
    for q in sent:
        by.setdefault((q.session_id, q.messages[0]["content"]), []).append(q)     # a copy: its session and salt
    assert 80 < len(sent) < 120 and all(len(c) == 4 for c in by.values())         # 2 whole copies and a part one
    for c in by.values():                                                          # in order, each extending the last
        assert all(b.at_s > a.at_s and b.messages[:len(a.messages)] == a.messages for a, b in zip(c, c[1:]))


def test_replay_takes_a_prompt_record_and_refuses_times_that_do_not_match_the_turns():
    one = W.replay([{"id": "p", "prompt": "x", "turn_arrivals_s": [3.0], "expected_output_tokens": 7}])
    assert len(one) == 1 and one[0]["arrival_s"] == 3.0 and one[0]["expected_output_tokens"] == 7
    with pytest.raises(ValueError, match="turn_arrivals_s"):
        W.replay([{"id": "c", "turn_arrivals_s": [1.0], "messages": [
            {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}])


def test_import_refuses_a_log_too_short_to_fit_and_a_request_without_time(tmp_path):
    with pytest.raises(ValueError, match="at least"):
        logs.build(write_log(tmp_path, agent_session("a", 0.0, 3)), tmp_path / "out")
    with pytest.raises(ValueError, match="needs `time`"):
        logs.read(write_log(tmp_path, [{"messages": [{"role": "user", "content": "x"}]}]))


def test_a_session_is_cut_into_sittings_at_long_gaps():
    assert [s.turns for s in cut([0.0, 10.0, 5000.0, 5010.0, 5020.0])] == [2, 3]
    assert [s.first_turn for s in cut([0.0, 10.0, 5000.0])] == [0, 2]


def test_turn_ends_default_to_after_each_user_message():
    msgs = [SYSTEM, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}]
    assert W.turn_ends({"messages": msgs}) == [2, 4]
    assert W.turn_ends({"messages": msgs, "turn_ends": [3, 4]}) == [3, 4]
