"""lab kernels insystem-agents --repo DIR --weights DIR --reference FILE --requests FILE --out DIR --budget USD [--n 4]

Agents that each change their own engine checkout, share one board and one GPU; judged as the search's programs are."""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

from lab.kernels.insystem import board
from lab.kernels.insystem.__main__ import setting
from lab.kernels.insystem.judge import MODEL, Judge, Settings
from lab.kernels.search.evaluate import WINNER

MODEL_NAME = "claude-opus-5-5"
ROOT = Path(__file__).resolve().parents[3]
ASK = """Make this engine's decode step faster. You work in your own checkout of the engine, the current directory;
its model is `{model}`. Other agents work on the same task in their own checkouts.

`./judge NOTE` builds your `{model}` into the engine, checks its outputs and times it, and prints the result. Every
result goes on the board with your note. The GPU runs one job at a time and is used only through `./judge`.
`./board read` prints the board; `./board post TEXT` adds a message; `./board show ID` prints a judged program.
The best program is the fastest judged one that is faster than the start beyond noise and passes the full check;
`./board take` replaces your `{model}` with it and prints its result.
The work ends when your budget of ${budget:.0f} is spent."""


def checkout(s: Settings, out: Path, name: str) -> Path:
    """The agent's engine checkout with its `judge` and `board` commands."""
    ws = out / "agents" / name
    if not ws.exists():
        shutil.copytree(s.repo, ws, symlinks=True)
    run = f'PYTHONPATH={ROOT} exec {sys.executable} -m lab.kernels.insystem.board --work {s.work} --agent {name}'
    for cmd, args in (("judge", 'judge "$*"'), ("board", '"$@"')):
        (ws / cmd).write_text(f"#!/bin/bash\n{run} {args}\n")
        (ws / cmd).chmod(0o755)
    return ws


async def agent(name: str, ws: Path, system: str, budget: float) -> float:
    """One agent's session; its cost."""
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
    options = ClaudeAgentOptions(model=MODEL_NAME, system_prompt=system, cwd=str(ws), setting_sources=[],
                                 permission_mode="bypassPermissions", max_budget_usd=budget)
    cost = 0.0
    with open(ws.parent / f"{name}.log", "a") as log:
        async for msg in query(prompt=ASK.format(model=MODEL, budget=budget), options=options):
            log.write(repr(msg)[:4000] + "\n")
            log.flush()
            if isinstance(msg, ResultMessage):
                cost = float(msg.total_cost_usd or 0.0)
    return cost


def best(judge: Judge, rows: list[dict]) -> dict | None:
    """The fastest program that became the best and passes the winner's check."""
    for r in sorted((r for r in rows if r.get("best")), key=lambda r: -r["metrics"]["combined_score"]):
        code = (judge.s.work / "programs" / r["program"]).read_text()
        if judge.stage(code, WINNER)["metrics"].get("correct") == 1.0:
            return r
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels insystem-agents")
    for name in ("repo", "weights", "reference", "requests", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--budget", required=True, type=float)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gpu", default="NVIDIA H200")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    s = Settings(a.repo.resolve(), out / "judge", a.weights.resolve(), a.reference.resolve(), a.requests.resolve())
    board.save(s)
    judge = Judge(s)
    system = setting(s, a.gpu, judge.baseline())
    names = [f"a{i}" for i in range(1, a.n + 1)]

    async def run() -> list[float]:
        return await asyncio.gather(*(agent(n, checkout(s, out, n), system, a.budget / a.n) for n in names))
    costs = asyncio.run(run())
    rows = board.rows(s.work)
    win = best(judge, rows)
    if win:
        shutil.copy2(s.work / "programs" / win["program"], out / "best_program.txt")
    print(json.dumps({"best": win, "cost": {"usd": round(sum(costs), 4), "evals": sum("metrics" in r for r in rows)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
