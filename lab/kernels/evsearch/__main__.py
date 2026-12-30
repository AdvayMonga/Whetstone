"""lab kernels evsearch --task T [--shapes SHAPES.json | --captures DIR ...] --out DIR [--initial PROGRAM.py]
                          [--samples DIR --shared-weights FILE]   (T = region:FIRST:LAST: its captures, its holder)
                          [--facts FILE] [--device cuda] [--seed N] [--ledger ROOT]

The evolutionary kernel search on one task (loop.py), then promotion: the top programs take the full check, are read for gaming
and are re-timed. The run is a `kernels` ledger record after every generation (`finished: false`) and at the end,
all under one run id; run again with the same --out, a search that stopped goes on from its last generation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from lab.kernels.eval import kernel_evaluator as jail
from lab.kernels.evolve.openevolve_run import _shapes, _target_tolerances, load_task, prepare, record, region_args, retime, setting, system_message, task_args, tolerances
from lab.kernels.library import block as other_implementations
from lab.kernels import detect
from lab.kernels.evsearch.diversity import Novelty, Similar
from lab.kernels.kernel_eval_tiers import Evaluator
from lab.kernels.kernel_search_llm import Claude
from lab.kernels.evsearch.calls import Calls
from lab.kernels.evsearch.loop import search
from lab.kernels.evsearch.search_records import Config
from lab.kernels.promote import DETECTOR, RETIME, TIMING_SHAPES
from lab.kernels.promote import exclude as _exclude
from lab.kernels.promote import stations as _stations

NAMER = "claude-opus-5-5"    # names and reviews a generation's changes
WRITER = "claude-sonnet-5-5"  # makes each change
EFFORT = "high"


def _embedder(root: Path):
    try:
        from lab.records.experiment_search import FastEmbed
        return FastEmbed(root / "index" / "models")
    except Exception:                            # noqa: BLE001
        print("no embedder (fastembed): close ideas are not matched", file=sys.stderr)
        return None


def _past(root: Path, task: str, embedder, run: str) -> list:
    """The task's distinct ideas from earlier runs on the ledger at `root` (the idea archive); `run`'s own are left out."""
    from lab.kernels import archive
    from whetstone.records import ledger
    mine = {r["id"] for r in ledger.records(root, kind="kernels", run=run)}
    out = []
    for e in archive.build(root, embedder):
        e.outcomes = [o for o in e.outcomes if o.run not in mine]
        if e.task == task and e.outcomes:
            out.append(e)
    return out


def run(argv: list[str] | None = None, namer: str = NAMER, writer: str = WRITER, retime_k: int = RETIME,
        detector: str | None = DETECTOR) -> dict:
    """The search of `argv`: {best, cost, nodes, out, ledger (its last record's id)}."""
    from whetstone.records import ledger
    ap = argparse.ArgumentParser(prog="lab kernels evsearch")
    task_args(ap)
    ap.add_argument("--shapes")
    ap.add_argument("--captures", action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", help="the ledger the run's `kernels` record goes to (default: this repo's)")
    ap.add_argument("--equal-captures", action="store_true", help="each --captures dir weighs the same in the shape counts")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--initial")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--facts", help="a text of further facts for every prompt, appended to the system message")
    a = ap.parse_args(argv)
    task, out = load_task(a), Path(a.out)
    tol = tolerances(_target_tolerances(task))
    sets, program = prepare(task, _shapes(task, a), out, a.device, tol, TIMING_SHAPES, a.initial, region_args(a))
    start = program.read_text()
    facts = [system_message(task), setting(task, sets, a.device, tol), Path(a.facts).read_text().strip() if a.facts else "",
             other_implementations(_stations(task, sets))]
    root = Path(a.ledger) if a.ledger else ledger.ROOT
    embedder, cfg = _embedder(ledger.ROOT), Config(seed=a.seed)
    evaluator, calls = Evaluator(counters=a.device.startswith("cuda")), Calls(out)
    judge = Claude(detector, EFFORT) if detector else None
    gaming = detect.detector(lambda s, u: calls(judge, "detect", None, s, u)[0]) if detector else None
    if not (out / "run_id").exists():
        (out / "run_id").write_text(f"kernels-{time.strftime('%Y%m%d-%H%M%S')}")
    run_id = (out / "run_id").read_text()

    def save(code: str, metrics: dict, done: int, finished: bool, retimed: list | None = None) -> dict:
        """The run so far as a `kernels` ledger record."""
        (out / "best_program.py").write_text(code)
        (out / "best_metrics.json").write_text(json.dumps(metrics, indent=1))
        blobs = {k: ledger.put_blob(out / f"{k}.jsonl", root, ".jsonl")
                 if (out / f"{k}.jsonl").exists() and (out / f"{k}.jsonl").stat().st_size else None
                 for k in ("hypotheses", "ideas", "calls", "texts")}
        reflection = out / "reflection.txt"
        cost = {"usd": round(calls.usd, 4), "model_calls": calls.n, "evals": evaluator.evals, "generations": done,
                "eval_s": jail.seconds(out / "eval_seconds.log")}
        return record(task, sets, [{"name": namer, "role": "namer", "effort": EFFORT},
                                   {"name": writer, "role": "writer", "effort": EFFORT}], cfg.generations, a.device,
                      out / "trace.jsonl", out / "best_program.py", metrics, retimed=retimed, tool="kernels.evsearch",
                      cost=cost, root=root, run=run_id,
                      extra={**blobs, "finished": finished,
                             "reflection": reflection.read_text() if reflection.exists() else ""})

    def each(done: int, population: list) -> None:
        top = max(population, key=lambda p: (p.usable, p.score, -p.generation))
        save(top.code, top.metrics, done, False)
    population, cost = search(start, "\n\n".join(f for f in facts if f),
                              Claude(namer, EFFORT, tools=True), Claude(writer, EFFORT), evaluator, Novelty(),
                              Similar(embedder, _past(root, task.name, embedder, run_id)), out, cfg, gaming, calls, each)
    exclude = _exclude(evaluator, gaming)
    code, metrics, retimed = retime(out / "trace.jsonl", retime_k, exclude=exclude)
    best = max(population, key=lambda p: (p.score, -p.generation))
    if code is None and (any("excluded" in r for r in retimed) or exclude(best.code, {"child_metrics": best.metrics})):
        best = population[0]                     # every candidate flagged: nothing is promoted over the start
    rec = save(code or best.code, metrics or best.metrics, cost["generations"], True, retimed)
    cost = rec["cost"]
    calls.close()
    return {"best": metrics or best.metrics, "cost": cost, "nodes": len(population), "out": str(out),
            "ledger": rec["id"]}


def main(argv: list[str] | None = None, **models) -> int:
    print(json.dumps(run(argv, **models)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
