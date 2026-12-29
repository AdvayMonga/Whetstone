"""A finished config search as the customer gets it: the winning config as their own serve command, and a report of
what it gains, what changed and why, and what was checked.

  lab configs export [--run RUN] [--out DIR]       default: the newest config search, into local/runs/configs/RUN/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lab.configs import graph
from lab.configs.config_search_task import Task
from whetstone.records import sync
from whetstone.records import ledger
from whetstone.records.remote import open_remote
from evals.targets import engine_paths


def lineage(records: list[dict], turn: int) -> list[dict]:
    """The records from the baseline to `turn`, each the parent of the next."""
    by = {r["config"]["turn"]: r for r in records}
    out = [by[turn]]
    while out[-1]["config"]["parent"] is not None:
        out.append(by[out[-1]["config"]["parent"]])
    return out[::-1]


def by_run(records) -> dict[str, list[dict]]:
    """Each run's records, by turn."""
    out: dict[str, list[dict]] = {}
    for r in records:
        out.setdefault(r["run"], []).append(r)
    return {k: sorted(v, key=lambda r: r["config"]["turn"]) for k, v in out.items()}


def best(records: list[dict]) -> dict:
    """The run's best record: the last that became the new best (the baseline if none did)."""
    return [r for r in records if r["result"].get("best")][-1]


def _flags(space, config: dict) -> str:
    return " ".join([*space.args(config), *(f"{k}={v}" for k, v in space.env(config).items())]) or "(defaults)"


def _accuracy(record: dict) -> dict[str, float]:
    """{task: % of the gate's items the config answered correctly}."""
    tasks = ((record["result"].get("gates") or {}).get("kl") or {}).get("accuracy") or {}
    return {t: 100 * v["cand_correct"] / v["n"] for t, v in tasks.items() if v.get("n")}


def report(run: str, records: list[dict], task: Task, model: str, max_model_len: int | None,
           grid: list[dict] | None = None) -> tuple[str, str]:
    """The serve command and the report (markdown) of the run's best config; `grid`: an auto_tune grid run's records
    on the same task, for comparison."""
    base, top, sp = records[0], best(records), task.space
    unit = base["result"]["unit"]
    cmd = sp.serve_command(top["result"]["settings"], model, max_model_len, (*task.fixed, *task.deploy))
    trials = [r for r in records[1:] if "error" not in r["result"]]
    lines = [f"# {model}: {run}", "",
             f"**{unit}**: {base['result']['value']:.4g} today, {top['result']['value']:.4g} with the config below "
             f"({top['result']['gain_pct']:+.1f}%).", "",
             f"Image: `{task.image or sp.image}`", "", "```bash", cmd, "```", ""]
    if grid:
        ok = [r["result"] for r in grid[1:] if r["result"].get("value") is not None]
        g = min(ok, key=lambda x: x["value"]) if task.goal.better == "lower" else max(ok, key=lambda x: x["value"])
        lines += [f"vLLM's auto_tune grid ({len(grid) - 1} configs, measured the same way): best {g['value']:.4g} "
                  f"with `{_flags(sp, g['settings'])}`; the config above is "
                  f"{task.goal.gain_pct(g['value'], top['result']['value']):+.1f}% against it.", ""]
    a, b = _accuracy(base), _accuracy(top)
    if a and b and top is not base:
        lines += ["Answers correct on the gate's tasks, today's config -> this one: "
                  + ", ".join(f"{t} {a[t]:.1f}% -> {b[t]:.1f}%" for t in a if t in b) + ".", ""]
    if top is base:
        lines += ["No config beat today's.", ""]
    else:
        lines += ["## What changed and why", ""]
        for r in lineage(records, top["config"]["turn"])[1:]:
            res = r["result"]
            lines.append(f"- turn {r['config']['turn']}, {r['config']['group'] or 'branch seed'}: "
                         f"`{_flags(sp, res['settings'])}`: {res['gain_pct']:+.1f}%. {res.get('hypothesis') or ''}")
        s = (top["result"].get("regime") or {}).get("summary") or {}
        if s.get("ttft_p99_s") is not None:
            lines += ["", f"At that load: p99 time to first token {s['ttft_p99_s']:.3g} s, p99 time per output token "
                          f"{s['tpot_p99_s'] * 1000:.3g} ms, {s['output_tok_per_s']:.4g} output tokens/s per replica."]
        lines.append("")
    gate = "the KL gate against the transformers reference" + (" and your eval" if task.goal.benchmark else "")
    lines += ["## How it was checked", "",
              f"- Every config served passed {gate} before it was measured.",
              f"- Regime: `{task.goal.regime}`, every config measured the same way.",
              f"- {len(trials)} configs tried, ${sum(r['cost']['usd'] for r in records):.0f} of GPU and model time.", ""]
    return cmd, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab configs export", description=__doc__.split("\n")[0])
    ap.add_argument("--run", help="default: the newest config search")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    from evals.targets import target_spec
    sync.pull_ledger(ledger.ROOT, open_remote())
    runs = by_run(ledger.records(kind="config"))
    grids = {k for k, rs in runs.items() if any(r["config"].get("group") == "auto_tune" for r in rs)}
    run = a.run or max(set(runs) - grids, default=None)
    recs = runs.get(run, [])
    if not recs or recs[0]["config"]["turn"] != 0:
        print(f"lab configs export: no config search {run or ''} with a baseline in the ledger", file=sys.stderr)
        return 1
    task = Task.parse(engine_paths.ENV_ROOT / recs[0]["config"]["task"], engine_paths.ENV_ROOT)
    t = target_spec.load(task.goal.target)
    same = [k for k in grids if runs[k][0]["config"].get("task") == recs[0]["config"]["task"]]
    cmd, text = report(run, recs, task, t.model, t.max_model_len, runs[max(same)] if same else None)
    out = a.out or ledger.ROOT.parent / "runs" / "configs" / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "serve.sh").write_text(cmd + "\n")
    (out / "graph.svg").write_text(graph.svg(recs))
    (out / "report.md").write_text(text + "\n![best so far](graph.svg)\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
