"""One run of the loop on its own GPU VM, which stops itself at the end; `lab status` reads it and deletes the VM.

  lab run [--task TASK.toml] [--n N|loop] [--budget USD]

No `--n` is one turn; `--n loop` runs until `--budget` is spent; `--budget` stops any run early.
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

from evals.targets import engine_paths

JOB = "lab.loop.loop_run_on_vm"
TASK = "lab/tasks/single_stream.toml"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab run", description=__doc__.split("\n")[0])
    ap.add_argument("--task", help=f"task TOML with a [goal] inside this repo (default: {TASK})")
    ap.add_argument("--n", help="turns: a number, or `loop` (until the budget is spent)")
    ap.add_argument("--budget", type=float, help="dollars; the run stops before the turn after they are spent")
    a = ap.parse_args(argv)
    from lab.infra.cloud import vm as lab_vm
    from lab.kernels.run import launch_kernel_search
    from lab.loop import run_turns, record, loop_run_status
    from lab.loop.run_prerequisites import engine_ref, setup
    from lab.goal import Goal
    run = f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    try:
        run_turns.plan(run, a.n, a.budget)
        task = (Path(a.task).resolve() if a.task else engine_paths.ENV_ROOT / TASK).relative_to(engine_paths.ENV_ROOT).as_posix()
        Goal.load(engine_paths.ENV_ROOT / task, engine_paths.ENV_ROOT)
    except (ValueError, OSError, KeyError) as e:
        print(f"lab run: nothing was started. {e}", file=sys.stderr)
        return 2
    v = lab_vm.VM()
    ref, unready = engine_ref(engine_paths.repo())
    problems = (*setup(v), *unready)
    if problems:
        print("lab run: nothing was started.\n" + "\n".join(f"- {p.what}\n  fix: {p.fix}" for p in problems),
              file=sys.stderr)
        return 2
    from whetstone.records.remote import open_remote
    remote = open_remote()
    last = record.last_run(remote)
    if loop_run_status.tidy(v, record.status(remote, last) if last else None):
        print(f"deleted {v.name}, the VM of {last}", flush=True)
    if v.provider.get(v.name) is not None:
        print(f"lab run: nothing was started. A VM named {v.name} already exists: `lab status` reads its run, "
              "`lab vm stop` deletes it.", file=sys.stderr)
        print(loop_run_status.billing(v))
        return 2
    launch_kernel_search.go(v, run, [JOB, "--task", task, *(["--n", a.n] if a.n else []),
                       *(["--budget", f"{a.budget:g}"] if a.budget is not None else []),
                       "--commit", ref["commit"], "--onto", ref["onto"], "--origin", ref["origin"]])
    print(f"{run}: running on {v.name}; `lab status` reads it. The VM stops itself at the end; `lab status` then "
          "deletes it.")
    print(loop_run_status.billing(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
