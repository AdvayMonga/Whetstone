"""The board of the agents on one kernel task (kernel.py): every program they try with its measurements, and what
they post. A program is `program.py` in the current directory, judged by the jailed evaluator one at a time.

  python -m lab.kernels.agents.kernel_board --work DIR --agent NAME check NOTE   (the quick check, not timed)
  python -m lab.kernels.agents.kernel_board --work DIR --agent NAME time NOTE    (checked, timed on the most-called shape)
  python -m lab.kernels.agents.kernel_board --work DIR --agent NAME judge NOTE   (checked and timed on every seen shape)
  python -m lab.kernels.agents.kernel_board --work DIR --agent NAME post TEXT
  python -m lab.kernels.agents.kernel_board --work DIR read | show ID | take | profile
Every command of an agent also prints the rows the other agents added since that agent's last command (`news`).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
from contextlib import contextmanager
from pathlib import Path

from lab.kernels.agents.rows import BEST, add, best, kept, news, rows
from lab.kernels.kernel_eval_tiers import COUNTERS, TIMED, Evaluator, jailed

PROGRAM = "program.py"
QUICK = {"check": 1, "time": 4}                  # the jailed evaluator's stages for a try


@contextmanager
def gpu(work: Path):
    """One evaluation at a time."""
    with open(work / "gpu.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _why(artifacts: dict) -> dict:
    """{error: the first failed gate's reason, else the evaluator's error}, or {}."""
    gates = json.loads(artifacts.get("gates") or "{}")
    why = next((f"{k}: {g['reason']}" for k, g in gates.items() if not g["passed"]), artifacts.get("error") or "")
    return {"error": why[-1500:]} if why else {}


def _timings(artifacts: dict) -> dict:
    """{timings: each timed shape's times and speedup}, or {}."""
    keys = ("shape", "candidate_ms", "baseline_ms", "speedup", "beyond_noise", "weight")
    got = json.loads(artifacts.get("timings") or "[]")
    return {"timings": [{k: x.get(k) for k in keys} for x in got]} if got else {}


def tried(work: Path, code: str, agent: str, note: str, stage: int, run=jailed) -> dict:
    """The row of `code` after one quick stage, with its timings; the program is kept."""
    with gpu(work):
        r = run(code, stage)
    row = add(work, {"agent": agent, "program": kept(work, code), "note": note, "quick": r["metrics"],
                     **_why(r["artifacts"])})
    return {**row, **_timings(r["artifacts"])}


def judged(work: Path, code: str, agent: str, note: str, run=jailed) -> dict:
    """The row of `code` checked and timed, with its timings; the program is kept under its id. It becomes the best
    when it scores above 1, above the best, and passes the full check."""
    pid = kept(work, code)
    with gpu(work):
        r = run(code, TIMED)
        m = r["metrics"]
        row = {"agent": agent, "program": pid, "note": note, "metrics": m, **_why(r["artifacts"])}
        top = ((best(work) or {}).get("metrics") or {}).get("combined_score", 1)
        if m.get("correct") == 1.0 and m.get("combined_score", 0) > top:
            why = Evaluator(run).fails(code)
            row["best"] = why is None
            if why:
                row["error"] = why
        row = add(work, row)
        if row.get("best"):
            (work / (BEST + ".tmp")).write_text(json.dumps(row))
            (work / (BEST + ".tmp")).replace(work / BEST)
    return {**row, **_timings(r["artifacts"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.kernels.agents.kernel_board")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--agent", default="")
    ap.add_argument("command", choices=["judge", "check", "time", "post", "read", "show", "take", "profile"])
    ap.add_argument("text", nargs="*")
    a = ap.parse_args(argv)
    a.text, program = " ".join(a.text), Path.cwd() / PROGRAM
    if a.command == "judge":
        print(json.dumps(judged(a.work, program.read_text(), a.agent, a.text)))
    elif a.command in QUICK:
        print(json.dumps(tried(a.work, program.read_text(), a.agent, a.text, QUICK[a.command])))
    elif a.command == "post":
        print(json.dumps(add(a.work, {"agent": a.agent, "text": a.text})))
    elif a.command == "read":
        print("\n".join(json.dumps(r) for r in rows(a.work)))
    elif a.command == "profile":
        with gpu(a.work):
            print(json.dumps(jailed(program.read_text(), COUNTERS)["artifacts"]))
    elif a.command == "show":
        print((a.work / "programs" / a.text).read_text())
    else:
        row = best(a.work)
        if row:
            program.write_text((a.work / "programs" / row["program"]).read_text())
        print(json.dumps(row))
    if a.agent and a.command != "read":
        print(json.dumps({"news": news(a.work, a.agent)}))
    elif a.agent:
        news(a.work, a.agent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
