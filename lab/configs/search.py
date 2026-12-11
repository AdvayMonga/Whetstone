"""The config search on this GPU host: the baseline measured NOISE_RUNS times for its band, the branches opened, then
turns that each measure one candidate on the branch with the highest score (lab/configs/score.py)."""
from __future__ import annotations

import itertools
import statistics
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

from lab.budget import Budget
from lab.configs import score as S
from lab.configs.bench import ServeError
from lab.configs.propose import Proposer
from lab.configs.space import Config
from lab.configs.task import Task
from lab.configs.tree import Branch, Node, Tree
from lab.loop import record as R
from lab.loop.loop import Plan
from lab.records import ledger
from lab.records.remote import Remote
from lab.targets import engine

NOISE_RUNS = 3
MAX_FAILED_TURNS = 3        # the run stops after this many failed turns in a row
# vLLM's benchmarks/auto_tune default grid, the tuning a vLLM customer can run for free
AUTOTUNE = {"max-num-seqs": (128, 256), "max-num-batched-tokens": (512, 1024, 2048, 4096)}


@dataclass(frozen=True)
class Parts:
    bench: object               # lab.configs.bench.Bench: serve, gate, measure
    proposer: Proposer
    stop: Callable[[], None]    # this host stops itself


@dataclass(frozen=True)
class Calibration:
    value: float                # the baseline's objective: the mean of its runs
    band_pct: float             # their run-to-run band
    runs: tuple                 # each run's objective
    base_score: float | None    # the baseline's benchmark score
    engine: dict                # the baseline's engine metrics
    hints: dict                 # where the baseline's load search ended, for each trial's to start there
    hours: float                # one run's hours


def calibrate(task: Task, bench, work: Path) -> Calibration:
    """The base config served NOISE_RUNS times and gated once; raises when it fails a gate or has no band."""
    from lab.evaltools import headline, search_hints
    from lab.gate.validate import RESOLUTION_PCT, band_pct
    obj, gpus = task.objective, task.space.gpus(task.base)
    values, first, gate, t0 = [], None, None, time.monotonic()
    for k in range(NOISE_RUNS):
        with bench.serve(task.base, work / f"run-{k}") as url:
            if gate is None:
                gate = bench.gate(url, None, work / "gate")
                if not gate["passed"]:
                    raise RuntimeError(f"the config served today fails the gates: {gate}")
            m = bench.measure(url, seed=k)
        first = first or m
        values.append(obj.value(m.result, gpus))
    band = band_pct(values, RESOLUTION_PCT)
    if band is None:
        raise RuntimeError(f"no noise band: fewer than two of {NOISE_RUNS} baseline runs were valid ({values})")
    return Calibration(statistics.mean(v for v in values if v is not None), band, tuple(values),
                       (gate.get("benchmark") or {}).get("score"), first.engine,
                       search_hints(headline([first.result])), (time.monotonic() - t0) / 3600 / NOISE_RUNS)


def _repo_path(p: Path) -> str:
    """`p` relative to this repo when inside it."""
    p = p.resolve()
    return p.relative_to(engine.ENV_ROOT).as_posix() if p.is_relative_to(engine.ENV_ROOT) else str(p)


def left(p: Plan, n: int, budget: Budget) -> float:
    """The share of the run left before turn `n`: of its turns, of its budget, the smaller."""
    shares = ([1 - (n - 1) / p.turns] if p.turns else []) + ([budget.remaining_usd / p.budget_usd]
                                                             if p.budget_usd else [])
    return min(shares, default=1.0)


def trial(task: Task, bench, cal: Calibration, settings: Config, work: Path) -> dict:
    """`settings` served, gated and, when it passes, measured: {passed, gates, value, gain_pct, regime, engine}."""
    with bench.serve(settings, work) as url:
        g = bench.gate(url, cal.base_score, work / "gate")
        if not g["passed"]:
            return {"passed": False, "gates": g, "value": None, "gain_pct": None}
        m = bench.measure(url, seed=0, hints=cal.hints, band_pct=cal.band_pct)
    value = task.objective.value(m.result, task.space.gpus(settings))
    return {"passed": True, "gates": g, "value": value, "gain_pct": task.objective.gain_pct(cal.value, value),
            "regime": {k: m.result.get(k) for k in ("value", "valid", "invalid_reasons", "summary")},
            "engine": m.engine}


def report(run: str, records: list[dict]) -> str:
    """The run in text: the baseline, then each turn's branch, change, outcome and whether it is the new best."""
    lines = [f"# {run}", ""]
    for r in records:
        res, c = r["result"], r["config"]
        if c["turn"] == 0:
            lines += [f"baseline: {res['value']:.4g} {res['unit']} (band {res['band_pct']:.1f}%)", ""]
            continue
        head = f"turn {c['turn']} [{', '.join(f'{k}={v}' for k, v in c['branch']) or 'main'}] {c.get('group') or 'seed'}"
        if res.get("error"):
            lines.append(f"{head}: failed: {res['error']}")
        elif res.get("unserved"):
            lines.append(f"{head}: did not serve: {res['unserved'][-300:]}")
        elif not res["passed"]:
            lines.append(f"{head}: gates failed")
        elif res["gain_pct"] is None:
            lines.append(f"{head}: no valid load")
        else:
            lines.append(f"{head}: {res['value']:.4g} ({res['gain_pct']:+.1f}%)" + (", new best" if res["best"] else ""))
    return "\n".join(lines) + "\n"


def autotune(task: Task) -> tuple[Task, list[Config]]:
    """The task with auto_tune's values allowed, and its grid laid over the task's base config."""
    values = {k: tuple(sorted({*task.space.knobs[k].values, *v})) for k, v in AUTOTUNE.items()}
    grid = [{**task.base, **dict(zip(AUTOTUNE, c))} for c in itertools.product(*AUTOTUNE.values())]
    return replace(task, space=task.space.with_values(values)), grid


def run(p: Plan, task: Task, parts: Parts, remote: Remote, work: Path, root: Path = ledger.ROOT,
        grid: list[Config] | None = None) -> list[dict]:
    """The run's records: the baseline, then one a turn; with `grid`, one a grid config instead of the search."""
    budget = Budget(float("inf") if p.budget_usd is None else p.budget_usd)
    space, obj, tree, records = task.space, task.objective, Tree(), []
    state = {"state": "running", "stage": "calibrate", "turn": 0, "wins": 0, "best_pct": 0.0, "vm": p.vm}
    mark, model_usd = time.monotonic(), 0.0

    def spent() -> float:
        """Charge the GPU time and model dollars since the last call; returns the budget's total."""
        nonlocal mark, model_usd
        now = time.monotonic()
        budget.spent_usd += Budget.gpu_usd(now - mark, p.gpu_usd_per_hour) + parts.proposer.usd - model_usd
        mark, model_usd = now, parts.proposer.usd
        return budget.spent_usd

    try:
        R.record(remote, p.run, state, root)
        cal = calibrate(task, parts.bench, work / "calibrate")
        parts.proposer.context["noise_band_pct"] = cal.band_pct
        main = space.branch(task.base)
        tree.add(Node(0, None, main, task.base, None, True, cal.value, 0.0, cal.hours))
        records.append(ledger.append({
            "kind": "config", "run": p.run, "config": {"turn": 0, "branch": list(main), "parent": None, "group": None,
                                                       "task": _repo_path(task.path)},
            "result": {"settings": task.base, "passed": True, "value": cal.value, "gain_pct": 0.0, "best": True,
                       "unit": obj.unit, "objective": asdict(obj), "band_pct": cal.band_pct,
                       "runs": cal.runs, "base_score": cal.base_score, "engine": cal.engine},
            "cost": {"usd": spent(), "seconds": cal.hours * 3600 * NOISE_RUNS}}, root))
        if grid is None:
            opened = parts.proposer.open(task.base, cal.engine)
            tree.branches[main] = Branch(main, task.base, *opened.main)
            for seed, ceiling, why in opened.branches:
                tree.branches.setdefault(space.branch(seed), Branch(space.branch(seed), seed, ceiling, why))
        spent()                             # the branches' model dollars, so a turn's cost is its own
        best_turn, best_pct, failed = 0, 0.0, 0
        turns = (range(1, len(grid) + 1) if grid is not None else itertools.count(1) if p.turns is None
                 else range(1, p.turns + 1))
        for n in turns:
            if budget.remaining_usd <= 0:
                state["stopped"] = "budget spent"
                break
            if failed >= MAX_FAILED_TURNS:
                state["stopped"] = f"{failed} turns in a row failed"
                break
            if grid is None:
                picked = S.pick(tree, left(p, n, budget), cal.band_pct, task.cost_weight, cal.hours)
                if picked is None:
                    state["stopped"] = "every branch is within its noise band of its ceiling"
                    break
                key, sc = picked
                res = {"score": asdict(sc), "ceiling_pct": tree.branches[key].ceiling_pct}
            else:
                key, res = space.branch(grid[n - 1]), {}
            state.update(stage="turn", turn=n, spent_usd=budget.spent_usd)
            R.record(remote, p.run, state, root)
            before, t0, node = budget.spent_usd, time.monotonic(), None
            try:
                best = tree.best(key)
                if grid is not None:        # a grid config, against the baseline
                    settings, parent, group, hyp, expect = grid[n - 1], 0, "auto_tune", "", None
                elif best is None:          # the branch's first trial: its seed
                    branch = tree.branches[key]
                    settings, parent, group, hyp, expect = branch.seed, 0, None, branch.reason, None
                else:
                    pr = parts.proposer.next(tree, key, best.settings,
                                             next(r for r in reversed(records) if r["config"]["turn"] == best.turn)
                                             ["result"].get("engine") or {})
                    settings, parent, group, hyp, expect = pr.settings, best.turn, pr.group, pr.hypothesis, pr.expect_pct
                    res["reflect"] = pr.reflect
                    if pr.ceiling is not None:
                        tree.revise(key, *pr.ceiling)
                        res["ceiling_pct"], res["ceiling_reason"] = pr.ceiling
                res.update(settings=settings, hypothesis=hyp, expect_pct=expect)
                try:
                    res.update(trial(task, parts.bench, cal, settings, work / f"turn-{n}"))
                except ServeError as e:     # a config that does not serve is measured as failed
                    res.update(passed=False, gain_pct=None, value=None, unserved=str(e)[-2000:])
                node = Node(n, parent, key, settings, group, res["passed"], res["value"], res["gain_pct"],
                            (time.monotonic() - t0) / 3600, hyp, expect, res.get("unserved", "")[-500:])
            except Exception as e:          # noqa: BLE001  a failed proposal is recorded; the run goes on
                res["error"] = f"{type(e).__name__}: {e}"[-2000:]
            if node is not None:
                tree.add(node)
            res["best"] = node is not None and node.gain_pct is not None and node.gain_pct > best_pct + cal.band_pct
            if res["best"]:
                best_turn, best_pct = n, node.gain_pct
                state.update(wins=state["wins"] + 1, best_pct=best_pct, best_turn=best_turn)
            failed = failed + 1 if "error" in res else 0
            records.append(ledger.append({
                "kind": "config", "run": p.run,
                "config": {"turn": n, "branch": list(key), "parent": node and node.parent, "group": node and node.group},
                "result": res, "cost": {"usd": spent() - before, "seconds": time.monotonic() - t0}}, root))
        state.update(state="done", stage="finish")
    except BaseException as e:              # noqa: BLE001  the run finishes and the host stops whatever happened
        state.update(state="failed", reason=f"{type(e).__name__}: {e}"[-2000:])
        raise
    finally:
        state["spent_usd"] = spent()
        R.finish(remote, p.run, state, records, parts.stop, root, report)
    return records
