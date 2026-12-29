"""The correctness reference built by worker jobs: each continues the last, until its meta.json is written."""
import json
import os

import pytest

os.environ.setdefault("LAB_TARGET", "evals/targets/inference-server.toml")

from lab.gate.correctness import hf
from lab.infra.runner import worker


class Worker:
    """Answers `per` items a call; writes meta.json once every item is answered."""

    def __init__(self, n: int, per: int):
        self.n, self.per, self.calls = n, per, 0

    def call(self, job, inputs, args, out):
        assert job == "reference" and args["tasks"] == ["mmlu_pro"]
        self.calls += 1
        prior = inputs["prior"] / "outputs.jsonl"
        rows = prior.read_text().splitlines() if prior.exists() else []
        rows += [json.dumps({"id": k}) for k in range(len(rows), min(self.n, len(rows) + self.per))]
        out.mkdir(parents=True, exist_ok=True)
        (out / "outputs.jsonl").write_text("\n".join(rows) + "\n")
        if len(rows) == self.n:
            (out / "meta.json").write_text("{}")
        return {"complete": len(rows) == self.n}


def test_build_calls_the_worker_until_the_reference_is_complete(tmp_path):
    wk = Worker(n=5, per=2)
    hf.build(tmp_path / "ref", ("mmlu_pro",), wk)
    assert wk.calls == 3 and (tmp_path / "ref" / "meta.json").exists()
    assert len((tmp_path / "ref" / "outputs.jsonl").read_text().splitlines()) == 5
    hf.build(tmp_path / "ref", ("mmlu_pro",), wk)                       # complete: no job
    assert wk.calls == 3
    with pytest.raises(RuntimeError, match="answered nothing new"):
        hf.build(tmp_path / "stuck", ("mmlu_pro",), Worker(n=5, per=0))


def test_the_reference_job_continues_the_prior_dir(tmp_path, monkeypatch):
    from lab.gate.correctness import tasks
    monkeypatch.setattr(tasks, "load", lambda names, seed=0: [{"id": "a"}, {"id": "b"}])
    seen = {}

    def reference(model, out, items, chat_kwargs, seconds):
        seen.update(model=model, items=items, seconds=seconds, prior=(out / "outputs.jsonl").read_text())
        return None

    (tmp_path / "prior").mkdir(); (tmp_path / "prior" / "outputs.jsonl").write_text("kept\n")
    reply = worker.Local(reference=reference).call("reference", {"prior": tmp_path / "prior"},
                                                   {"tasks": ["mmlu_pro"], "seconds": 5}, tmp_path / "out")
    assert reply == {"complete": False} and seen["prior"] == "kept\n" and seen["seconds"] == 5
    assert seen["items"] == [{"id": "a"}, {"id": "b"}] and seen["model"]


def test_a_model_without_sdpa_is_loaded_with_flex_attention(monkeypatch):
    import sys
    import types

    asked = []

    class LM:
        def cuda(self):
            return self

        def eval(self):
            return self

    def from_pretrained(model, torch_dtype, attn_implementation):
        asked.append(attn_implementation)
        if attn_implementation == "sdpa" and model == "openai/gpt-oss-20b":
            raise ValueError("GptOssForCausalLM does not support an attention implementation through sdpa")
        return LM()

    registered, called = {}, []
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=from_pretrained),
        AttentionInterface=types.SimpleNamespace(register=registered.__setitem__)))
    monkeypatch.setitem(sys.modules, "transformers.integrations.flex_attention", types.SimpleNamespace(
        flex_attention_forward=lambda *a, **kw: called.append(kw)))
    hf.load("Qwen/Qwen3-30B-A3B")
    hf.load("openai/gpt-oss-20b")
    assert asked == ["sdpa", "sdpa", "flex_attention"]
    registered["flex_attention"]("module", "q", "k", "v", None, scaling=0.1)       # with the tiles that compile
    assert called == [{"kernel_options": hf.FLEX_TILES, "scaling": 0.1}]


class Tok:
    """Decodes ids as the pieces they index; special pieces are dropped with skip_special_tokens."""
    PIECES = ["<|channel|>", "analysis", "<|message|>", "think", "<|end|>", "<|start|>assistant", "final", "4", "Hi"]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(p for p in (self.PIECES[i] for i in ids) if not (skip_special_tokens and p.startswith("<|")))


def test_the_reference_answer_is_what_a_server_returns_as_content():
    reasoning = [0, 1, 2, 3, 4, 5]                                     # analysis channel, then a new message
    assert hf.answer(Tok(), reasoning + [0, 6, 2, 7]) == "4"          # gpt-oss: the final channel only
    assert hf.answer(Tok(), reasoning) == ""                          # cut off before answering
    assert hf.answer(Tok(), [8]) == "Hi"                              # no channels: everything


def test_divergence_sequences_score_the_generated_ids_when_kept():
    from lab.gate.correctness.gate_run import sequences

    class Enc:
        def chat_ids(self, messages): return [100, 101]
        def encode(self, text): return [ord(c) for c in text]

    items = [{"id": "a", "messages": []}, {"id": "b", "messages": []}, {"id": "c", "messages": []}]
    outputs = {"a": {"text": "", "ids": [0, 1, 4]},          # gpt-oss cut off while reasoning: still scored
               "b": {"text": "Hi"}, "c": {"text": ""}}       # no ids: the text re-encoded; nothing to score
    assert sequences(items, outputs, Enc(), 10) == [{"id": "a", "ids": [100, 101, 0, 1, 4], "start": 2},
                                                    {"id": "b", "ids": [100, 101, 72, 105], "start": 2}]
