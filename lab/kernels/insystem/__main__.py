"""lab kernels insystem --repo DIR --weights DIR --reference FILE --requests FILE --out DIR [--generations N] [--seed N]

The kernel search on insystem's model directory, each program judged inside the engine (judge.py)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lab.kernels.insystem.judge import MODEL, Judge, Settings
from lab.kernels.insystem.program import pack
from lab.kernels.search.__main__ import EFFORT, NAMER, WRITER
from lab.kernels.search.calls import Calls
from lab.kernels.search.diversity import Novelty, Similar
from lab.kernels.search.evaluate import WINNER, Evaluator
from lab.kernels.search.llm import Claude
from lab.kernels.search.loop import search
from lab.kernels.search.program import Config

GOAL = ("The program is the model directory of an LLM inference engine: every file of it, each after a `//=== path` "
        "line. `forward.rs` queues one step's kernel launches; `kernels/*.cu` are the CUDA kernels it launches; "
        "`weights.rs` loads the weights and lays them out. A changed program is built into the engine beside the "
        "program the search started from.")


def setting(s: Settings, gpu: str, times: dict) -> str:
    """The facts a program is judged under."""
    return "\n".join([
        GOAL, "# The setting (facts)",
        f"GPU: {gpu}; kernels are compiled by nvcc for {s.arch} with -O3 -std=c++17.",
        f"The engine serves {s.limit} requests of the corpus, {s.concurrency} in flight. Each decode step is replayed "
        "four times as CUDA graphs: start, program, program, start. The score is the start's total decode time over "
        "the program's; `ci95_low` and `ci95_high` are its 95% interval over steps.",
        "Before it is timed a program's outputs are checked against the reference model's log-probabilities; a "
        "program picked to build on is checked in six engine modes.",
        f"The start's time per op of a step: {json.dumps(times)}"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels insystem")
    for name in ("repo", "weights", "reference", "requests", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--generations", type=int, default=Config().generations)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", default="NVIDIA H200")
    a = ap.parse_args(argv)
    s = Settings(a.repo.resolve(), a.out.resolve() / "judge", a.weights.resolve(), a.reference.resolve(), a.requests.resolve())
    judge, calls = Judge(s), Calls(a.out)
    evaluator = Evaluator(judge.stage)
    population, cost = search(pack(s.repo / MODEL), setting(s, a.gpu, judge.baseline()), Claude(NAMER, EFFORT),
                              Claude(WRITER, EFFORT), evaluator, Novelty(), Similar(), a.out,
                              Config(generations=a.generations, seed=a.seed), calls=calls)
    best = population[0]
    for p in sorted(population[1:], key=lambda p: -p.score):
        if p.usable and p.metrics["ci95_low"] > 1 and not evaluator.fails(p.code, WINNER):
            best = p
            break
    (a.out / "best_program.txt").write_text(best.code)
    calls.close()
    print(json.dumps({"best": best.metrics, "cost": {**cost, "usd": round(calls.usd, 4)}, "nodes": len(population)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
