"""lab kernels agents --task T [--shapes SHAPES.json | --captures DIR ...] --out DIR --budget USD [--n 4]
                          [--initial PROGRAM.py] [--device cuda]

Agents on one kernel task: each changes its own `program.py`, they share one board (kernel_board.py), one GPU and one
budget (sessions.py), and every program is judged by the jailed evaluator. An agent's shell and file tools reach
only its own directory and no network (confine.py); the run answers its commands. At the end the
top judged programs take the winner's check, are read for gaming and are re-timed, as the evolutionary search's are (promote.py). Run
again with the same --out, a run that stopped goes on. No file under --out holds a held-out shape."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import torch

from lab.kernels.eval import kernel_evaluator as jail
from lab.kernels.evolve.openevolve_run import _shapes, _target_tolerances, load_task, prepare, record, region_args, retime, setting, system_message, task_args, tolerances
from lab.kernels.agents import confine
from lab.kernels.agents.rows import rows
from lab.kernels.agents.sessions import MODEL_NAME, Pool, sessions
from lab.kernels.library import block as other_implementations
from lab.kernels import detect
from lab.kernels.tasks.shapes import seen_only
from lab.kernels.promote import DETECTOR, RETIME, TIMING_SHAPES, exclude, stations
from lab.kernels.agents.kernel_board import PROGRAM
from lab.kernels.kernel_eval_tiers import Evaluator
from lab.kernels.kernel_search_llm import Claude

ROOT = Path(__file__).resolve().parents[3]
ASK = """Make this kernel faster. The program is `program.py` in the current directory. Other agents work on the
same task in their own directories.

`./check NOTE` builds your program and checks its outputs. `./time NOTE` does that and times it on the most-called
shape. `./judge NOTE` checks it and times it on every seen shape, printing its score and each shape's speedup; only a
judged program can become the best. Every result of the three goes on the board with your note. `./board profile`
prints your program's ncu counters.
The GPU runs one job at a time and is used only through these commands.
Your shell and file tools read and write only the current directory, and reach no network.
`./board read` prints the board; `./board post TEXT` adds a message; `./board show ID` prints a program on the board.
Each of your commands also prints what the other agents put on the board since your last one (`news`).
The best program is the highest-scoring judged one that scores above 1 and passes the full check; `./board take`
replaces your `program.py` with it and prints its result.
All agents draw on one budget of ${budget:.2f}; the work ends when it is spent."""


COMMANDS = {"judge": "judge", "check": "check", "time": "time", "board": None}


def workspace(out: Path, name: str, start: str) -> tuple[Path, bool]:
    """(the agent's directory with its program and its commands, whether it was there before)."""
    ws = out / "work" / name
    kept = ws.exists()
    if not kept:
        ws.mkdir(parents=True)
        (ws / PROGRAM).write_text(start)
    confine.commands(ws, COMMANDS)
    return ws, kept


def answering(out: Path, name: str):
    """The run answering agent `name`'s commands with its board; the event that stops it."""
    return confine.serve(out / "work" / name, [sys.executable, "-m", "lab.kernels.agents.kernel_board", "--work",
                                               str(out / "judge"), "--agent", name],
                         {**os.environ, "PYTHONPATH": str(ROOT)}, (PROGRAM,))


def finish(task, sets: dict, out: Path, start: str, device: str, usd: float, gaming=None, **cost) -> dict:
    """The run's winner (the start when no program is promoted) and its `kernels` ledger record."""
    judged = [r for r in rows(out / "judge") if "metrics" in r]
    trace = out / "trace.jsonl"
    trace.write_text("".join(json.dumps({
        "child_id": r["program"], "parent_id": None, "iteration": i, "child_metrics": r["metrics"],
        "child_code": (out / "judge" / "programs" / r["program"]).read_text()}) + "\n" for i, r in enumerate(judged)))
    code, metrics, retimed = retime(trace, RETIME, exclude=exclude(Evaluator(), gaming))
    (out / "best_program.py").write_text(code or start)
    rec = record(task, sets, [{"name": MODEL_NAME, "role": "agent"}], len(judged), device, trace,
                 out / "best_program.py", metrics, retimed=retimed, tool="kernels.agents",
                 cost={"usd": round(usd, 4), "evals": len(judged), "eval_s": jail.seconds(out / "eval_seconds.log"),
                       **cost})
    return {"best": metrics, "cost": rec["cost"], "nodes": len(judged), "out": str(out), "ledger": rec["id"]}


def run(argv: list[str] | None = None) -> dict:
    """The agents of `argv`: {best, cost, nodes, out, ledger (its record's id)}."""
    ap = argparse.ArgumentParser(prog="lab kernels agents")
    task_args(ap)
    ap.add_argument("--shapes")
    ap.add_argument("--captures", action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", required=True, type=float)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--initial")
    a = ap.parse_args(argv)
    task, out = load_task(a), Path(a.out).resolve()
    tol = tolerances(_target_tolerances(task))
    sets, program = prepare(task, seen_only(_shapes(task, a)), out, a.device, tol, TIMING_SHAPES, a.initial, region_args(a))
    start = program.read_text()
    system = "\n\n".join(f for f in (system_message(task), setting(task, sets, a.device, tol),
                                     other_implementations(stations(task, sets))) if f)
    logs = out / "agents"
    for d in (logs, out / "judge"):
        d.mkdir(exist_ok=True)
    pool = Pool(a.budget, sum(json.loads(f.read_text()).get("usd", 0.0) for f in logs.glob("*.json")))

    names = [f"a{i}" for i in range(1, a.n + 1)]
    spaces = {n: workspace(out, n, start) for n in names}
    hidden = [ROOT, out, *(Path(p) for p in [a.shapes, *(a.captures or [])] if p)]

    async def go() -> list[dict]:
        return await asyncio.gather(*(
            sessions(n, *spaces[n], ASK.format(budget=pool.total), logs, system, pool,
                     more=confine.options(spaces[n][0], hidden)) for n in names))
    stops = [answering(out, n) for n in names]
    try:
        ends = asyncio.run(go())
    finally:
        for stop in stops:
            stop.set()
    reader, spent = Claude(DETECTOR), [0.0]

    def read(system: str, user: str) -> str:
        text, usd = reader(system, user)
        spent[0] += usd
        return text
    uncounted = sum(e["uncounted"] for e in ends)
    return finish(task, sets, out, start, a.device, sum(e["usd"] for e in ends) + spent[0], detect.detector(read),
                  **({"uncounted_sessions": uncounted} if uncounted else {}))


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
