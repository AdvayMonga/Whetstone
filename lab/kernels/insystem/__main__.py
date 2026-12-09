"""lab kernels insystem --repo DIR --weights DIR --reference FILE --requests FILE --out DIR [--scratch DIR]
                        [--generations N] [--seed N]

The kernel search on insystem's model directory, each program judged inside the engine (judge.py)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lab.kernels.insystem import board
from lab.kernels.insystem.finish import DETECTOR, finish
from lab.kernels.insystem.judge import MODEL, Judge, Settings
from lab.kernels.insystem.program import pack
from lab.kernels.search import detect
from lab.kernels.search.__main__ import EFFORT, NAMER, WRITER, _embedder
from lab.kernels.search.calls import Calls
from lab.kernels.search.diversity import Novelty, Similar
from lab.kernels.search.evaluate import Evaluator
from lab.kernels.search.llm import Claude
from lab.kernels.search.loop import search
from lab.kernels.search.program import Config

GOAL = ("The program is the model directory of an LLM inference engine: every file of it, each after a `//=== path` "
        "line. `forward.rs` queues one step's kernel launches; `kernels/*.cu` are the CUDA kernels it launches; "
        "`weights.rs` loads the weights and lays them out. A changed program is built into the engine beside the "
        "program the search started from.")


def setting(s: Settings, gpu: str, times: dict, counters: dict) -> str:
    """The facts a program is judged under."""
    return "\n".join([
        GOAL, "# The setting (facts)",
        f"GPU: {gpu}; kernels are compiled by nvcc for {s.arch} with -O3 -std=c++17.",
        f"The engine serves the corpus once under each load: {' and '.join(map(str, s.loads))} requests in flight, as "
        "many requests served. Each decode step is replayed four times as CUDA graphs: start, program, program, "
        "start. A load's speedup is the start's total decode time over the program's (`speedup_at_N`), with a 95% "
        "interval over steps. The score is the geometric mean of the loads' speedups; `ci95_low` is the lowest low "
        "end of their intervals and `ci95_high` the highest high end.",
        "Before it is timed a program's outputs are checked against the reference model's log-probabilities; a "
        "program picked to build on is checked in six engine modes.",
        f"The start's time per op of a step, by load: {json.dumps(times)}",
        "The start's kernels over one decode step of one request, by total time, each with its launches and the ncu "
        f"counters of its longest launch: {counters.get('ncu') or counters.get('ncu_error')}"])


def facts(s: Settings, judge: Judge, gpu: str) -> str:
    """The setting, from the start measured now."""
    from lab.kernels.insystem.judge import BIN
    return setting(s, gpu, judge.baseline(), judge.counters(s.repo / BIN, judge.base))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels insystem")
    for name in ("repo", "weights", "reference", "requests", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--scratch", type=Path, help="build slots and built programs (default: in --out)")
    ap.add_argument("--generations", type=int, default=Config().generations)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", default="NVIDIA H200")
    a = ap.parse_args(argv)
    s = Settings(a.repo.resolve(), a.out.resolve() / "judge", a.weights.resolve(), a.reference.resolve(),
                 a.requests.resolve(), scratch=a.scratch and a.scratch.resolve())
    board.save(s)
    judge, calls = Judge(s), Calls(a.out)
    from lab.records import ledger
    population, _ = search(pack(s.repo / MODEL), facts(s, judge, a.gpu), Claude(NAMER, EFFORT),
                           Claude(WRITER, EFFORT), Evaluator(judge.stage, counters=True), Novelty(), Similar(_embedder(ledger.ROOT)),
                           a.out, Config(generations=a.generations, seed=a.seed), calls=calls)
    reader = Claude(DETECTOR, EFFORT)
    gaming = detect.detector(lambda sy, u: calls(reader, "detect", None, sy, u)[0])
    r = finish(judge, a.out, "search", [{"code": p.code, "metrics": p.metrics} for p in population[1:]], calls.usd,
               gaming)
    calls.close()
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
