"""One config search on its own GPU VM, which stops itself at the end; `lab status` reads it and deletes the VM.

  lab configs run --task TASK.toml [--n N|loop] [--budget USD] [--grid autotune]

No `--n` is one turn after the baseline; `--n loop` runs until `--budget` is spent; `--budget` stops any run early.
`--grid autotune` measures vLLM auto_tune's grid on the task instead of searching: the bar a search has to beat.
The task, its target and its traffic reach the VM by the store, so a customer's (under local/, never in git) can run.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from pathlib import Path

from lab.goal import TRAFFIC_FILES
from evals.targets import engine_paths

JOB = "lab.configs.config_search_on_vm"


def inputs_prefix(run: str) -> str:
    """Where a run's input files are in the store, each under its path in this repo."""
    return f"runs/configs/{run}/inputs/"


def inputs(task) -> list[Path]:
    """The files a run of `task` reads: the task, its target and its traffic, all inside this repo."""
    g = task.goal
    target = g.target or Path(os.environ.get("LAB_TARGET") or "")
    files = [task.path, target.resolve(), *([g.traffic / f for f in TRAFFIC_FILES] if g.traffic else [])]
    if missing := [str(p) for p in files if not p.is_file()]:
        raise OSError(f"missing {', '.join(missing)}" + (" (`lab traffic import` writes the traffic)"
                                                          if g.traffic else ""))
    return [p.resolve().relative_to(engine_paths.ENV_ROOT) for p in files]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab configs run", description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, help="config task TOML inside this repo (lab/configs/tasks/)")
    ap.add_argument("--n", help="turns: a number, or `loop` (until the budget is spent)")
    ap.add_argument("--budget", type=float, help="dollars; the run stops before the turn after they are spent")
    ap.add_argument("--grid", choices=("autotune",), help="measure vLLM auto_tune's grid instead of searching")
    a = ap.parse_args(argv)
    from lab.configs.config_search_task import Task
    from lab.infra.cloud import vm as lab_vm
    from lab.kernels.run import launch_kernel_search
    from lab.loop import run_turns, record, loop_run_status
    from lab.loop.run_prerequisites import setup
    run = f"configs-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    try:
        run_turns.plan(run, a.n, a.budget)
        task = Path(a.task).resolve().relative_to(engine_paths.ENV_ROOT).as_posix()
        parsed = Task.parse(engine_paths.ENV_ROOT / task, engine_paths.ENV_ROOT)
        if parsed.goal.target is not None:
            os.environ["LAB_TARGET"] = str(parsed.goal.target)
        files = inputs(parsed)
    except (ValueError, OSError, KeyError) as e:
        print(f"lab configs run: nothing was started. {e}", file=sys.stderr)
        return 2
    v = lab_vm.VM()
    problems = setup(v, push=False)
    if problems:
        print("lab configs run: nothing was started.\n" + "\n".join(f"- {p.what}\n  fix: {p.fix}" for p in problems),
              file=sys.stderr)
        return 2
    from whetstone.records.remote import open_remote
    remote = open_remote()
    last = record.last_run(remote)
    if loop_run_status.tidy(v, record.status(remote, last) if last else None):
        print(f"deleted {v.name}, the VM of {last}", flush=True)
    if v.provider.get(v.name) is not None:
        print(f"lab configs run: nothing was started. A VM named {v.name} already exists: `lab status` reads its run, "
              "`lab vm stop` deletes it.", file=sys.stderr)
        print(loop_run_status.billing(v))
        return 2
    for rel in files:
        remote.put(inputs_prefix(run) + rel.as_posix(), engine_paths.ENV_ROOT / rel)
    launch_kernel_search.go(v, run, [JOB, "--task", task, *(["--n", a.n] if a.n else []),
                       *(["--budget", f"{a.budget:g}"] if a.budget is not None else []),
                       *(["--grid", a.grid] if a.grid else [])])
    print(f"{run}: running on {v.name}; `lab status` reads it, `lab configs graph` draws it. The VM stops itself at "
          "the end; `lab status` then deletes it.")
    print(loop_run_status.billing(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
