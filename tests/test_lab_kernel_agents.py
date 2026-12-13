"""The agents on one kernel task (lab/kernels/agents/kernel.py, kernel_board.py): the board's best, an agent's commands
and the run's end, on CPU with the toy task."""
from __future__ import annotations

import json
import subprocess
from collections import Counter

import pytest

torch = pytest.importorskip("torch")

from lab.kernels.agents import kernel as agents  # noqa: E402
from lab.kernels.agents import kernel_board as board  # noqa: E402

FAST = "import torch\n\n\ndef kernel(x, w):\n    r = x.float()\n" \
       "    return (r / torch.sqrt((r * r).mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)\n"


def test_the_best_scores_above_one_above_the_best_and_passes_the_full_check(tmp_path):
    scores = {"a": 1.2, "b": 1.1, "c": 1.5, "d": 0.9}

    def run(code, stage):
        if stage == board.TIMED:
            return {"metrics": {"correct": 1.0, "combined_score": scores[code]},
                    "artifacts": {"timings": json.dumps([{"shape": [8], "speedup": scores[code], "clock": "x"}])}}
        return {"metrics": {"correct": float(code != "c")},
                "artifacts": {"gates": json.dumps({"layouts": {"passed": False, "reason": "differs"}})}}
    a = board.judged(tmp_path, "a", "a1", "first", run)
    assert a["best"] and a["timings"] == [{"shape": [8], "candidate_ms": None, "baseline_ms": None, "speedup": 1.2,
                                           "beyond_noise": None, "weight": None}]
    assert "best" not in board.judged(tmp_path, "b", "a2", "slower than the best", run)
    c = board.judged(tmp_path, "c", "a2", "fails the full check", run)
    assert c["best"] is False and c["error"] == "layouts: differs"
    assert "best" not in board.judged(tmp_path, "d", "a1", "slower than the start", run)
    assert board.best(tmp_path)["program"] == a["program"] and len(board.rows(tmp_path)) == 4
    assert board.tried(tmp_path, "a", "a1", "quick", 1, run)["quick"] == {"correct": 1.0}


def test_agents_judge_their_programs_and_the_run_ends_with_a_record(tmp_path, monkeypatch):
    from lab.kernels.evolve.run import prepare, tolerances
    from lab.kernels.tasks import load, shapes
    from lab.records import ledger
    for k in ("KERNEL_EVAL_CONFIG", "KERNELS_EVAL_LOG"):
        monkeypatch.setenv(k, "")                    # prepare sets them; restored after the test
    monkeypatch.setenv("LAB_NO_JAIL", "1")
    monkeypatch.setattr(ledger, "ROOT", tmp_path / "ledger")
    task, out = load("toy_rmsnorm"), tmp_path / "run"
    sets, program = prepare(task, shapes.split(task, Counter()), out, "cpu", tolerances(None), 8, None, {})
    start = program.read_text()
    (out / "judge").mkdir()
    ws, kept = agents.workspace(out, "a1", start)
    assert not kept and (ws / board.PROGRAM).read_text() == start and agents.workspace(out, "a1", "x")[1]
    assert (ws / board.PROGRAM).read_text() == start

    def cmd(*argv):
        return [json.loads(x) for x in subprocess.run(argv, cwd=ws, capture_output=True, text=True,
                                                      check=True).stdout.splitlines()]
    assert cmd("./check", "the start")[0]["quick"]["correct"] == 1.0
    slow = cmd("./judge", "the start")[0]
    (ws / board.PROGRAM).write_text(FAST)
    fast, news = cmd("./judge", "all rows at once")
    assert fast["metrics"]["combined_score"] > slow["metrics"]["combined_score"] and news == {"news": []}
    assert len(fast["timings"]) == len(sets["seen"])
    r = agents.finish(task, sets, out, start, "cpu", 1.234)
    assert (out / "best_program.py").read_text() == FAST and r["nodes"] == 2 and r["cost"]["usd"] == 1.234
    rec = next(x for x in ledger.records(ledger.ROOT) if x["id"] == r["ledger"])
    assert rec["tool"] == "kernels.agents" and rec["result"]["best"] == r["best"]
