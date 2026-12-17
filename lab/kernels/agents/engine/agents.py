"""lab kernels engine --repo DIR --weights DIR --reference FILE --requests FILE --out DIR --budget USD
                      [--target decode|prefill] [--loads 1,16,64,256] [--scratch DIR] [--n 4] [--library DIR] [--facts FILE]

Agents that each change their own engine checkout, share one board, one GPU and one budget, each program
judged inside the engine (judge.py) by the commands of the target's `[agents]` table. An agent's session is given the budget a slice at a time and goes on, when its turn ends, for as long
as the budget lasts. A run stopped part way goes on: an agent whose checkout is still on this disk goes on with its
session, and what a stopped slice had spent is not in the run's dollars (`uncounted_sessions`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

from lab.kernels.agents.engine import board
from lab.kernels.agents.engine.finish import DETECTOR, finish
from lab.kernels.agents.engine.judge import PHASES, Judge, Settings
from lab.kernels.agents.sessions import Pool, sessions

ROOT = Path(__file__).resolve().parents[4]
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



def setting(s: Settings, gpu: str, times: dict, counters: dict) -> str:
    """The facts a program is judged under."""
    other = PHASES[1 - PHASES.index(s.target)]
    return "\n".join([
        s.engine["goal"], "# The setting (facts)",
        f"GPU: {gpu}; {s.engine['compiler'].format(arch=s.engine['arch'])}.",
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
        f"run's winner is checked in {len(s.engine['check_modes'])} engine modes.",
        f"The start's time per op of a step, by load: {json.dumps(times)}",
        "The start's kernels over one decode step of one request, by total time, each with its launches and the ncu "
        f"counters of its longest launch: {counters.get('ncu') or counters.get('ncu_error')}"])


def facts(s: Settings, judge: Judge, gpu: str) -> str:
    """The setting, from the start measured now."""
    return setting(s, gpu, judge.baseline(), judge.counters(s.repo / s.engine["binary"], judge.base))


def checkout(s: Settings, name: str, library: Path | None = None) -> Path:
    """The agent's engine checkout with its commands and, as `reference/`, the library."""
    ws = (s.scratch or s.work) / "agents" / name
    if not ws.exists():
        shutil.copytree(s.repo, ws, symlinks=True)
        if library:
            shutil.copytree(library, ws / "reference", symlinks=True)
    run = f'PYTHONPATH={ROOT} exec {sys.executable} -m lab.kernels.agents.engine.board --work {s.work} --agent {name}'
    for cmd, args in (("judge", 'judge "$@"'), ("check", 'check "$@"'), ("time", 'time "$@"'), ("board", '"$@"')):
        (ws / cmd).write_text(f"#!/bin/bash\n{run} {args}\n")
        (ws / cmd).chmod(0o755)
    return ws


async def agent(name: str, s: Settings, logs: Path, system: str, pool: Pool, library: Path | None = None,
                ask=None) -> dict:
    """One agent in its engine checkout, until the pool is dry (`sessions`)."""
    kept = ((s.scratch or s.work) / "agents" / name).exists()
    first = ASK.format(
        model=s.engine["program"], budget=pool.total, library=f"\n`reference/` holds public implementations: "
        f"{', '.join(sorted(p.name for p in library.iterdir()))}." if library else "")
    return await sessions(name, checkout(s, name, library), kept, first, logs, system, pool, ask)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels engine")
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
    from evals.targets import target
    s = Settings(a.repo.resolve(), out / "judge", a.weights.resolve(), a.reference.resolve(), a.requests.resolve(),
                 target.load().raw["agents"], loads=tuple(map(int, a.loads.split(","))), target=a.target,
                 scratch=a.scratch and a.scratch.resolve())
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
    from lab.kernels import detect
    from lab.kernels.llm import Claude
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
