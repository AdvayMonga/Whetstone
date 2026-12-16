"""lab kernels insystem --repo DIR --weights DIR --reference FILE --requests FILE --out DIR --budget USD
                        [--target decode|prefill] [--loads 1,16,64,256] [--scratch DIR] [--n 4] [--library DIR] [--facts FILE]

Agents that each change their own engine checkout, share one board, one GPU and one budget, each program
judged inside the engine (judge.py). An agent's session is given the budget a slice at a time and goes on, when its turn ends, for as long
as the budget lasts. A run stopped part way goes on: an agent whose checkout is still on this disk goes on with its
session, and what a stopped slice had spent is not in the run's dollars (`uncounted_sessions`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

from lab.kernels.insystem import board
from lab.kernels.insystem.finish import DETECTOR, finish
from lab.kernels.insystem.judge import MODEL, PHASES, Judge, Settings

MODEL_NAME = "claude-opus-5-5"
TOOLS = ["Read", "Grep", "Glob", "Edit", "Write", "Bash"]
ROOT = Path(__file__).resolve().parents[3]
SLICE = 10.0                                     # dollars a session is given at a time
LEAST = 0.5                                      # a slice smaller than this is not started
ASK = """Make this engine's decode step faster. You work in your own checkout of the engine, the current directory;
its model is `{model}`. Other agents work on the same task in their own checkouts.

`./check NOTE` builds your `{model}` into the engine and checks its outputs. `./time LOAD NOTE` does that and times
it with LOAD requests in flight, printing its speedup and its time per op of a step. `./judge NOTE` checks it and
times it under every load; only a judged program can become the best. Every result of the three goes on the board
with your note. `./board profile` builds it and prints its kernels' ncu counters over one decode step of one request.
The GPU runs one job at a time and is used only through these commands.
`./board read` prints the board; `./board post TEXT` adds a message; `./board show ID` prints a program on the board.
Each of your commands also prints what the other agents put on the board since your last one (`news`).
The best program is a judged one that is faster than the start beyond noise and passes the full check; a later
one replaces it when it scores higher and, timed against it, is faster beyond noise (`over_best`);
`./board take` replaces your `{model}` with it and prints its result.{library}
All agents draw on one budget of ${budget:.2f}; the work ends when it is spent."""
AGAIN = "This machine stopped and started again. Your session and your checkout are as they were."
MORE = "Your turn ended. ${left:.2f} of the shared budget is left."


GOAL = ("The program is the model directory of an LLM inference engine: every file of it, each after a `//=== path` "
        "line. `forward.rs` queues one step's kernel launches; `kernels/*.cu` are the CUDA kernels it launches; "
        "`weights.rs` loads the weights and lays them out. A changed program is built into the engine beside the "
        "program the run started from.")


def setting(s: Settings, gpu: str, times: dict, counters: dict) -> str:
    """The facts a program is judged under."""
    other = PHASES[1 - PHASES.index(s.target)]
    return "\n".join([
        GOAL, "# The setting (facts)",
        f"GPU: {gpu}; kernels are compiled by nvcc for {s.arch} with -O3 -std=c++17.",
        f"The engine serves the corpus once under each load: {' and '.join(map(str, s.loads))} requests in flight, as "
        "many requests served. Each step is run four times: start, program, program, start (a decode step, in which "
        "every sequence adds one token, as CUDA graphs; any other step, which prefills, eagerly). The steps this "
        f"run is scored on are the {s.target} steps. A load's speedup is the start's total time over the program's "
        "on those steps (`speedup_at_N`), with a 95% interval over steps. The score is the geometric mean of the "
        "loads' speedups and `score_low` the low end of its 95% interval; `ci95_low` is the lowest low end of the "
        "loads' intervals and `ci95_high` the highest high end. "
        f"The speedups on the other steps are reported as `{other}_speedup_at_N`. A program becomes the best, and "
        f"can be the run's winner, only when `score_low` is above 1, no load's interval lies wholly below 1 "
        f"(`slower`) and no load's interval on the {other} steps "
        f"lies wholly below 1 (`{other}_slower`).",
        "Before it is timed a program's outputs are checked against the reference model's log-probabilities; the "
        "run's winner is checked in six engine modes.",
        f"The start's time per op of a step, by load: {json.dumps(times)}",
        "The start's kernels over one decode step of one request, by total time, each with its launches and the ncu "
        f"counters of its longest launch: {counters.get('ncu') or counters.get('ncu_error')}"])


def facts(s: Settings, judge: Judge, gpu: str) -> str:
    """The setting, from the start measured now."""
    from lab.kernels.insystem.judge import BIN
    return setting(s, gpu, judge.baseline(), judge.counters(s.repo / BIN, judge.base))


class Pool:
    """The shared budget: `take` reserves a slice, `settle` replaces the reservation with what was spent."""

    def __init__(self, total: float, spent: float = 0.0):
        self.total, self.spent, self.held = total, spent, 0.0

    @property
    def left(self) -> float:
        return self.total - self.spent - self.held

    def take(self) -> float:
        grant = min(SLICE, self.left)
        if grant < LEAST:
            return 0.0
        self.held += grant
        return grant

    def settle(self, grant: float, cost: float) -> None:
        self.held -= grant
        self.spent += cost


def checkout(s: Settings, name: str, library: Path | None = None) -> Path:
    """The agent's engine checkout with its commands and, as `reference/`, the library."""
    ws = (s.scratch or s.work) / "agents" / name
    if not ws.exists():
        shutil.copytree(s.repo, ws, symlinks=True)
        if library:
            shutil.copytree(library, ws / "reference", symlinks=True)
    run = f'PYTHONPATH={ROOT} exec {sys.executable} -m lab.kernels.insystem.board --work {s.work} --agent {name}'
    for cmd, args in (("judge", 'judge "$@"'), ("check", 'check "$@"'), ("time", 'time "$@"'), ("board", '"$@"')):
        (ws / cmd).write_text(f"#!/bin/bash\n{run} {args}\n")
        (ws / cmd).chmod(0o755)
    return ws


async def agent(name: str, s: Settings, logs: Path, system: str, pool: Pool, library: Path | None = None,
                ask=None) -> dict:
    """One agent, until the pool is dry: {usd, uncounted (the slices of it that were stopped)}. `logs/NAME.json`
    holds its session, the session's cost so far (`total`) and the agent's dollars. `ask(prompt, options)` yields a
    session's messages (default: the SDK's)."""
    state = logs / f"{name}.json"
    had = {"uncounted": 0, "usd": 0.0, "total": 0.0, **(json.loads(state.read_text()) if state.exists() else {})}
    kept = (s.scratch or s.work) / "agents" / name
    if had.pop("open", False):
        had["uncounted"] += 1
    if not kept.exists():
        had.pop("session", None)
        had["total"] = 0.0
    prompt = AGAIN if had.get("session") else ASK.format(
        model=MODEL, budget=pool.total, library=f"\n`reference/` holds public implementations: "
        f"{', '.join(sorted(p.name for p in library.iterdir()))}." if library else "")
    ws = checkout(s, name, library)
    if ask is None:
        from claude_agent_sdk import ClaudeAgentOptions, query

        def ask(prompt, o):
            return query(prompt=prompt, options=ClaudeAgentOptions(**o))
    while grant := pool.take():
        options = dict(model=MODEL_NAME, system_prompt=system, cwd=str(ws), setting_sources=[], tools=TOOLS,
                       allowed_tools=TOOLS, permission_mode="dontAsk", max_budget_usd=grant, resume=had.get("session"))
        had["open"] = True
        state.write_text(json.dumps(had))
        cost = None
        with open(logs / f"{name}.log", "a") as log:
            try:
                async for msg in ask(prompt, options):
                    log.write(repr(msg)[:4000] + "\n")
                    log.flush()
                    sid = getattr(msg, "session_id", None) or (getattr(msg, "data", None) or {}).get("session_id")
                    if sid and had.get("session") != sid:
                        had["session"] = sid
                        state.write_text(json.dumps(had))
                    if hasattr(msg, "total_cost_usd"):       # the session's cost so far, over all its slices
                        cost = float(msg.total_cost_usd or 0.0) - had["total"]
            except Exception as e:                           # noqa: BLE001  the SDK raises when a slice is spent
                log.write(f"ended: {e}\n")
                if "budget" not in str(e).lower():
                    raise
        cost = grant if cost is None else cost
        pool.settle(grant, cost)
        had.update(usd=had["usd"] + cost, total=had["total"] + cost, open=False)
        state.write_text(json.dumps(had))
        prompt = MORE.format(left=pool.left)
    return had


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels insystem")
    for name in ("repo", "weights", "reference", "requests", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--budget", required=True, type=float)
    ap.add_argument("--scratch", type=Path, help="checkouts, build slots and built programs (default: in --out)")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--library", type=Path, help="public implementations, copied into each checkout as reference/")
    ap.add_argument("--facts", type=Path, help="more facts for the agents' setting")
    ap.add_argument("--target", choices=PHASES, default="decode", help="the steps the score is over")
    ap.add_argument("--loads", default="1,16,64,256", help="requests in flight the corpus is served under, e.g. 16,32,64")
    ap.add_argument("--gpu", default="NVIDIA H200")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    s = Settings(a.repo.resolve(), out / "judge", a.weights.resolve(), a.reference.resolve(), a.requests.resolve(),
                 loads=tuple(map(int, a.loads.split(","))), target=a.target, scratch=a.scratch and a.scratch.resolve())
    (out / "agents").mkdir(parents=True, exist_ok=True)
    board.save(s)
    judge = Judge(s)
    system = facts(s, judge, a.gpu) + (f"\n{a.facts.read_text()}" if a.facts else "")
    names = [f"a{i}" for i in range(1, a.n + 1)]

    before = [json.loads(f.read_text()).get("usd", 0.0) for f in (out / "agents").glob("*.json")]
    pool = Pool(a.budget, sum(before))

    async def run() -> list[dict]:
        return await asyncio.gather(*(agent(n, s, out / "agents", system, pool, a.library) for n in names))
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
    r = finish(judge, out, programs, sum(e["usd"] for e in ends) + spent[0], detect.detector(read),
               uncounted_sessions=sum(e["uncounted"] for e in ends))
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
