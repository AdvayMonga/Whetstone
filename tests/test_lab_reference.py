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


class Rows(list):
    """Just enough of a 2-D tensor for `hf.generate`: rows[k, a:] = values, rows[:, a:], cuda(), tolist()."""

    def __setitem__(self, key, value):
        k, cols = key
        n = len(self[k][cols])
        self[k][cols] = [value] * n if isinstance(value, int) else list(value)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return Rows(r[key[1]] for r in self)
        return list.__getitem__(self, key)

    def cuda(self):
        return self

    def tolist(self):
        return [list(r) for r in self]


def test_a_batch_the_gpu_has_no_room_for_is_split_in_half(monkeypatch):
    import sys
    import types

    class OOM(RuntimeError):
        pass

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        long=int, full=lambda shape, v, dtype: Rows([v] * shape[1] for _ in range(shape[0])),
        zeros_like=lambda x: Rows([0] * len(x[0]) for _ in x), tensor=list,
        cuda=types.SimpleNamespace(OutOfMemoryError=OOM, empty_cache=lambda: None)))

    class LM:
        sizes = []

        def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
            self.sizes.append(len(input_ids))
            if len(input_ids) > 2:
                raise OOM
            return Rows(r + [r[-1] + 100] * max_new_tokens for r in input_ids.tolist())

    batch = [({"id": k, "max_tokens": 2}, [k] * (k + 1)) for k in range(5)]
    lm = LM()
    assert hf.generate(lm, batch, pad=0) == [[k + 100, k + 100] for k in range(5)]
    assert lm.sizes == [5, 2, 3, 1, 2]
