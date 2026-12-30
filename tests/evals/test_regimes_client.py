"""Fixed-length requests: sent at the reference length with ignore_eos; an answer that ends before it is truncated."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fake_engine import make_server  # noqa: E402

from evals.loadgen import workload as W  # noqa: E402
from evals.loadgen.timed_chat_request import Request, send, wall_clock  # noqa: E402

REC = {"id": "r", "prompt": "hi", "max_tokens": 2048, "session_id": "s", "turn_index": 0}


def test_a_measured_record_is_sent_at_its_length_or_the_regimes():
    assert W.to_request(REC).max_tokens == 2048 and not W.to_request(REC).ignore_eos
    fixed = {**REC, "expected_output_tokens": 37}
    assert (W.to_request(fixed).max_tokens, W.to_request(fixed).ignore_eos) == (37, True)
    assert (W.to_request(fixed, max_tokens=64).max_tokens, W.to_request(fixed, max_tokens=64).ignore_eos) == (64, True)


def test_a_fixed_length_answer_runs_to_max_tokens_and_an_early_stop_is_truncated():
    srv, plain = make_server(slots=2, token_s=0.0, out_tokens=5), make_server(token_s=0.0, out_tokens=5, ignore_eos=False)
    url = f"http://127.0.0.1:{srv.server_port}"
    clock = wall_clock()
    try:
        row = send(url, "m", Request("a", [{"role": "user", "content": "hi"}], 12, ignore_eos=True), clock(), clock)
        assert (row.status, row.n_tokens, row.finish_reason) == ("ok", 12, "length")
        row = send(url, "m", Request("b", [{"role": "user", "content": "hi"}], 12), clock(), clock)
        assert (row.status, row.n_tokens) == ("ok", 5)                       # natural stop
        row = send(f"http://127.0.0.1:{plain.server_port}", "m",
                   Request("c", [{"role": "user", "content": "hi"}], 12, ignore_eos=True), clock(), clock)
        assert row.status == "truncated" and "before max_tokens" in row.detail   # the server ignored ignore_eos
    finally:
        srv.shutdown()
        plain.shutdown()


def test_streamed_reasoning_counts_as_generated_text():
    from evals.loadgen.timed_chat_request import Row, _Stream
    s, t = _Stream(), iter([1.0, 2.0, 3.0])
    for d in ({"reasoning_content": "think"}, {"reasoning": "more"}, {"content": "42"}):
        s.feed(b"data: " + json.dumps({"choices": [{"delta": d, "finish_reason": None}]}).encode(), lambda: next(t))
    s.feed(b"data: [DONE]", None)
    row = s.row(Row("a", "", 0.0, 0.0), Request("a", [], 3), 0.0, 4.0, lambda x: x.split())
    assert (row.status, row.text, row.ttft_s) == ("ok", "thinkmore42", 1.0)


def test_tokens_without_text_are_not_a_silent_drop():
    from evals.loadgen.timed_chat_request import Row, _Stream
    def row(usage):
        s = _Stream()
        for chunk in ({"choices": [{"delta": {"content": ""}, "finish_reason": "length"}]}, {"choices": [], "usage": usage}):
            s.feed(b"data: " + json.dumps(chunk).encode(), lambda: 1.0)
        s.feed(b"data: [DONE]", None)
        return s.row(Row("a", "", 0.0, 0.0), Request("a", [], 3), 0.0, 4.0, None)
    assert row({"prompt_tokens": 9, "completion_tokens": 3}).status == "ok"      # a reasoning model's channel header
    assert row({"prompt_tokens": 9, "completion_tokens": 0}).status == "silent_drop"


def test_token_ids_are_sent_as_a_streamed_text_completion():
    srv = make_server(token_s=0.0, out_tokens=5)
    clock = wall_clock()
    try:
        row = send(f"http://127.0.0.1:{srv.server_port}", "m", Request("a", [], 7, ignore_eos=True, prompt_ids=[5, 6, 7]),
                   clock(), clock)
        assert (row.status, row.n_tokens, row.prompt_tokens, row.finish_reason) == ("ok", 7, 3, "length")
    finally:
        srv.shutdown()


def test_each_shared_prefix_turn_gets_its_own_measured_length():
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    rec = {**REC, "messages": msgs, "expected_output_tokens": 9, "expected_turn_output_tokens": [4, 9]}
    turns = W.conversations([rec])[0]
    reqs = [W.to_request(t, 0.0) for t in turns]
    assert [(r.max_tokens, r.ignore_eos) for r in reqs] == [(4, True), (9, True)]
    unmeasured = {**REC, "messages": msgs}
    assert [W.to_request(t, 0.0).ignore_eos for t in W.conversations([unmeasured])[0]] == [False, False]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
