"""The agents on one kernel task (lab/kernels/agents/kernel.py, kernel_board.py): the board's best, an agent's commands
and the run's end, on CPU with the toy task."""
from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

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
    from lab.kernels.evolve.openevolve_run import prepare, tolerances
    from lab.kernels.tasks import load, shapes
    from whetstone.records import ledger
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
    stop = agents.answering(out, "a1")

    def cmd(*argv):
        return [json.loads(x) for x in subprocess.run(argv, cwd=ws, capture_output=True, text=True,
                                                      check=True).stdout.splitlines()]
    assert cmd("./check", "the start")[0]["quick"]["correct"] == 1.0
    slow = cmd("./judge", "the start")[0]
    (ws / board.PROGRAM).write_text(FAST)
    fast, news = cmd("./judge", "all rows at once")
    assert fast["metrics"]["combined_score"] > slow["metrics"]["combined_score"] and news == {"news": []}
    assert len(fast["timings"]) == len(sets["seen"])
    stop.set()
    r = agents.finish(task, sets, out, start, "cpu", 1.234)
    assert (out / "best_program.py").read_text() == FAST and r["nodes"] == 2 and r["cost"]["usd"] == 1.234
    rec = next(x for x in ledger.records(ledger.ROOT) if x["id"] == r["ledger"])
    assert rec["tool"] == "kernels.agents" and rec["result"]["best"] == r["best"]


def test_no_file_an_arm_can_reach_holds_a_held_out_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_NO_JAIL", "1")
    from lab.kernels import kernel_search_ab
    from lab.kernels.tasks import load
    from lab.kernels.tasks.shapes import seen_only
    t = load("toy_rmsnorm")
    held = [list(x) for x in t.heldout_default]
    sets = {"seen": list(t.seen_default), "heldout": list(t.heldout_default), "cut": {"0": held[0]},
            "calls": {json.dumps(list(s)): 1 for s in (*t.seen_default, *t.heldout_default)}}
    assert seen_only(sets) == {"seen": sets["seen"], "heldout": [],
                               "calls": {json.dumps(list(s)): 1 for s in t.seen_default}}
    found = []

    def arm(a, out, seed):
        given = json.loads(Path(a.shapes).read_text())
        texts = [p.read_text() for p in tmp_path.rglob("*") if p.is_file()]
        found.append((given["heldout"], [h for h in held if any(json.dumps(h) in x for x in texts)]))
        (out / "best_program.py").write_text((Path(kernel_search_ab.__file__).parent / "evolve/seeds/toy_rmsnorm.py").read_text())
        return {"ledger": None}
    saved = dict(kernel_search_ab.ARMS)
    kernel_search_ab.ARMS["kernels.agents"] = arm
    try:
        assert kernel_search_ab.main(["--task", t.name, "--out", str(tmp_path / "ab"), "--device", "cpu", "--seeds", "2"], sets=sets) == 0
    finally:
        kernel_search_ab.ARMS.update(saved)
    assert found == [([], []), ([], [])]                      # the second seed ran before the first was gated
    rows = json.loads((tmp_path / "ab" / "ab.json").read_text())
    assert len(rows) == 2 and all(r["heldout_speedup"] > 0 and r["gates_passed"] for r in rows)
    assert not any("shapes.json" == p.name for p in tmp_path.rglob("*"))
