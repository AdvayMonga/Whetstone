"""lab kernels insystem-agents --repo DIR --weights DIR --reference FILE --requests FILE --out DIR --budget USD
                               [--scratch DIR] [--n 4]

Agents that each change their own engine checkout, share one board and one GPU; judged as the search's programs are.
A run stopped part way goes on: an agent that ended is not run again, one whose checkout is still on this disk goes on
with its session, and what a stopped session had spent is not in the run's dollars (`uncounted_sessions`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

from lab.kernels.insystem import board
from lab.kernels.insystem.__main__ import facts
from lab.kernels.insystem.finish import DETECTOR, finish
from lab.kernels.insystem.judge import MODEL, Judge, Settings

MODEL_NAME = "claude-opus-5-5"
TOOLS = ["Read", "Grep", "Glob", "Edit", "Write", "Bash"]
ROOT = Path(__file__).resolve().parents[3]
ASK = """Make this engine's decode step faster. You work in your own checkout of the engine, the current directory;
its model is `{model}`. Other agents work on the same task in their own checkouts.

`./judge NOTE` builds your `{model}` into the engine, checks its outputs and times it, and prints the result. Every
result goes on the board with your note. `./board profile` builds it and prints its kernels' ncu counters over one
decode step. The GPU runs one job at a time and is used only through these two commands.
`./board read` prints the board; `./board post TEXT` adds a message; `./board show ID` prints a judged program.
The best program is the fastest judged one that is faster than the start beyond noise and passes the full check;
`./board take` replaces your `{model}` with it and prints its result.
The work ends when your budget of ${budget:.2f} is spent."""
AGAIN = "This machine stopped and started again. Your session and your checkout are as they were."


def checkout(s: Settings, name: str) -> Path:
    """The agent's engine checkout with its `judge` and `board` commands."""
    ws = (s.scratch or s.work) / "agents" / name
    if not ws.exists():
        shutil.copytree(s.repo, ws, symlinks=True)
    run = f'PYTHONPATH={ROOT} exec {sys.executable} -m lab.kernels.insystem.board --work {s.work} --agent {name}'
    for cmd, args in (("judge", 'judge "$*"'), ("board", '"$@"')):
        (ws / cmd).write_text(f"#!/bin/bash\n{run} {args}\n")
        (ws / cmd).chmod(0o755)
    return ws


async def agent(name: str, s: Settings, logs: Path, system: str, budget: float, ask=None) -> dict:
    """One agent's session, to its end: {usd, uncounted (the sessions of it that were stopped)}. `logs/NAME.json`
    holds its session, then its end. `ask(prompt, options)` yields the session's messages (default: the SDK's)."""
    state = logs / f"{name}.json"
    had = json.loads(state.read_text()) if state.exists() else {}
    if "usd" in had:
        return had
    kept = (s.scratch or s.work) / "agents" / name
    session = had.get("session") if kept.exists() else None
    ws = checkout(s, name)
    if ask is None:
        from claude_agent_sdk import ClaudeAgentOptions, query

        def ask(prompt, o):
            return query(prompt=prompt, options=ClaudeAgentOptions(**o))
    options = dict(model=MODEL_NAME, system_prompt=system, cwd=str(ws), setting_sources=[], tools=TOOLS,
                   allowed_tools=TOOLS, permission_mode="dontAsk", max_budget_usd=budget, resume=session)
    had = {"uncounted": had.get("uncounted", 0) + ("session" in had)}
    with open(logs / f"{name}.log", "a") as log:
        async for msg in ask(AGAIN if session else ASK.format(model=MODEL, budget=budget), options):
            log.write(repr(msg)[:4000] + "\n")
            log.flush()
            sid = getattr(msg, "session_id", None) or (getattr(msg, "data", None) or {}).get("session_id")
            if sid and had.get("session") != sid:
                had["session"] = sid
                state.write_text(json.dumps(had))
            if hasattr(msg, "total_cost_usd"):
                had["usd"] = float(msg.total_cost_usd or 0.0)
    had.setdefault("usd", 0.0)
    state.write_text(json.dumps(had))
    return had


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels insystem-agents")
    for name in ("repo", "weights", "reference", "requests", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--budget", required=True, type=float)
    ap.add_argument("--scratch", type=Path, help="checkouts, build slots and built programs (default: in --out)")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gpu", default="NVIDIA H200")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    s = Settings(a.repo.resolve(), out / "judge", a.weights.resolve(), a.reference.resolve(), a.requests.resolve(),
                 scratch=a.scratch and a.scratch.resolve())
    (out / "agents").mkdir(parents=True, exist_ok=True)
    board.save(s)
    judge = Judge(s)
    system = facts(s, judge, a.gpu)
    names = [f"a{i}" for i in range(1, a.n + 1)]

    async def run() -> list[dict]:
        return await asyncio.gather(*(agent(n, s, out / "agents", system, a.budget / a.n) for n in names))
    ends = asyncio.run(run())
    from lab.kernels.search import detect
    from lab.kernels.search.llm import Claude
    reader, spent = Claude(DETECTOR), [0.0]

    def read(system: str, user: str) -> str:
        text, usd = reader(system, user)
        spent[0] += usd
        return text
    programs = [{"code": (s.work / "programs" / r["program"]).read_text(), "metrics": r["metrics"]}
                for r in board.rows(s.work) if "metrics" in r]
    r = finish(judge, out, "agents", programs, sum(e["usd"] for e in ends) + spent[0], detect.detector(read),
               uncounted_sessions=sum(e["uncounted"] for e in ends))
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
