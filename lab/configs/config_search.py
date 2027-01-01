"""The config search on this GPU host: the baseline measured, the branches opened, then
turns that each measure one candidate on the branch with the highest score (lab/configs/branch_score.py)."""
from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

from evals.baselines import autotune as autotune_grid
from evals.regimes import saturated
from whetstone.agents.budget import Budget
from lab.configs import branch_score as S
from lab.configs.server import ServeError
from lab.configs.propose import Proposer
from lab.configs.space import Config
from lab.configs.config_search_task import Task
from lab.configs.tree import Branch, Node, Tree
from lab.engine_evaluator import TOL
from lab.loop import record as R
from lab.loop.run_turns import Plan
from whetstone.gpu import nvidia_smi
from whetstone.records import ledger
from whetstone.records.remote import Remote
from evals.targets import engine_paths

MAX_FAILED_TURNS = 3        # the run stops after this many failed turns in a row


@dataclass(frozen=True)
class Parts:
    server: object              # lab.configs.server.Server: serves a config
    evaluator: object           # lab.engine_evaluator.Evaluator: checks and measures what is served
    proposer: Proposer
    stop: Callable[[], None]    # this host stops itself


@dataclass(frozen=True)
class Calibration:
    value: float                # the baseline's objective
    base_score: float | None    # the baseline's benchmark score
    gates: dict                 # the baseline's gate result
    engine: dict                # the baseline's engine metrics
    ready_s: float              # its launch, to serving
    hours: float                # the measurement's hours
    curve: list | None = None   # the baseline's saturated curve, where the regime has one


def calibrate(task: Task, parts: Parts, work: Path) -> Calibration:
    """The base config served, checked and measured; raises when it fails a check or has no valid measurement."""
    t0 = time.monotonic()
    with parts.server.serve(task.base, work) as url:
        r = parts.evaluator.evaluate(url, task.space.gpus(task.base), None, work)
    if not r["passed"]:
        raise RuntimeError(f"the config served today fails the checks: {r['gates']}")
    if r["value"] is None:
        raise RuntimeError(f"the config served today has no valid measurement: {r['regime'].get('invalid_reasons')}")
    return Calibration(r["value"], (r["gates"].get("benchmark") or {}).get("score"), r["gates"], r["engine"],
                       parts.server.ready_s, (time.monotonic() - t0) / 3600, r["regime"].get("curve"))


def _repo_path(p: Path) -> str:
    """`p` relative to this repo when inside it."""
    p = p.resolve()
    return p.relative_to(engine_paths.ENV_ROOT).as_posix() if p.is_relative_to(engine_paths.ENV_ROOT) else str(p)


def trial(task: Task, parts: Parts, cal: Calibration, settings: Config, work: Path) -> dict:
    """`settings` served, checked and, when it passes, measured: {passed, gates, value, gain_pct, ready_s, regime,
    engine}."""
    with parts.server.serve(settings, work) as url:
        r = parts.evaluator.evaluate(url, task.space.gpus(settings), cal.base_score, work)
    return {**r, "gain_pct": task.goal.gain_pct(cal.value, r["value"]), "ready_s": parts.server.ready_s}


def report(run: str, records: list[dict]) -> str:
    """The run in text: the baseline, then each turn's branch, change, outcome and whether it is the new best."""
    lines = [f"# {run}", ""]
    for r in records:
        res, c = r["result"], r["config"]
        if c["turn"] == 0:
            lines += [f"baseline: {res['value']:.4g} {res['unit']}", ""]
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
    """The task with auto_tune's values allowed, and its grid (evals/baselines/autotune.py) over the base config."""
    values = {k: tuple(sorted({*task.space.knobs[k].values, *v})) for k, v in autotune_grid.GRID.items()}
    return replace(task, space=task.space.with_values(values)), autotune_grid.configs(task.base)


def run(p: Plan, task: Task, parts: Parts, remote: Remote, work: Path, root: Path = ledger.ROOT,
        grid: list[Config] | None = None) -> list[dict]:
    """The run's records: the baseline, then one a turn; with `grid`, one a grid config instead of the search."""
    budget = Budget(float("inf") if p.budget_usd is None else p.budget_usd)
    space, goal, tree, records = task.space, task.goal, Tree(), []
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
        cal = calibrate(task, parts, work / "calibrate")
        g = nvidia_smi.query()                             # the machine every value of this run was measured on
        main = space.branch(task.base)
        tree.add(Node(0, None, main, task.base, None, True, cal.value, 0.0, cal.hours))
        records.append(ledger.append({
            "kind": "config", "run": p.run, "config": {"turn": 0, "branch": list(main), "parent": None, "group": None,
                                                       "task": _repo_path(task.path)},
            "result": {"settings": task.base, "passed": True, "value": cal.value, "gain_pct": 0.0, "best": True,
                       "unit": goal.unit, "objective": goal.record(),
                       "base_score": cal.base_score, "gates": cal.gates, "engine": cal.engine, "ready_s": cal.ready_s,
                       "gpu": g and {"name": g["name"], "driver_version": g["driver_version"]}},
            "cost": {"usd": spent(), "seconds": cal.hours * 3600}}, root))
        if grid is None:
            opened = parts.proposer.open(task.base, cal.engine)
            tree.branches[main] = Branch(main, task.base, *opened.main)
            for seed, ceiling, why in opened.branches:
                tree.branches.setdefault(space.branch(seed), Branch(space.branch(seed), seed, ceiling, why))
        spent()                             # the branches' model dollars, so a turn's cost is its own
        best_turn, best_pct, failed, champ = 0, 0.0, 0, cal.curve
        turns = (range(1, len(grid) + 1) if grid is not None else itertools.count(1) if p.turns is None
                 else range(1, p.turns + 1))
        for n in turns:
            if budget.remaining_usd <= 0:
                state["stopped"] = "budget spent"
                break
            if failed >= MAX_FAILED_TURNS:
                state["stopped"] = f"{failed} turns in a row failed"
                break
            if grid is None and goal.stop_at_pct is not None and best_pct >= goal.stop_at_pct:
                state["stopped"] = f"the goal's {goal.stop_at_pct:g}% gain was reached"
                break
            if grid is None:
                picked = S.pick(tree, task.cost_weight, cal.hours)
                if picked is None:
                    state["stopped"] = "every branch is at its ceiling"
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
                    res.update(trial(task, parts, cal, settings, work / f"turn-{n}"))
                except ServeError as e:     # a config that does not serve is measured as failed
                    res.update(passed=False, gain_pct=None, value=None, unserved=str(e)[-2000:])
                node = Node(n, parent, key, settings, group, res["passed"], res["value"], res["gain_pct"],
                            (time.monotonic() - t0) / 3600, hyp, expect, res.get("unserved", "")[-500:])
            except Exception as e:          # noqa: BLE001  a failed proposal is recorded; the run goes on
                res["error"] = f"{type(e).__name__}: {e}"[-2000:]
            res["best"] = node is not None and node.gain_pct is not None and node.gain_pct > best_pct
            if res["best"] and goal.metric == "curve":     # a curve win is also nowhere worse than the best's curve
                res["dominance"] = saturated.dominance(res["regime"].get("curve"), champ, TOL)
                res["best"] = res["dominance"]["nowhere_worse"]
                if not res["best"]:                         # nor does the tree take it as a branch's best to build on
                    node = replace(node, gain_pct=None)
            if node is not None:
                tree.add(node)
            if res["best"]:
                best_turn, best_pct, champ = n, node.gain_pct, res["regime"].get("curve")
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
