"""A kernel search on its own GPU VM, to its end: the VM saves to the store after every generation and stops itself
when the search ends; `lab kernels status` reads it and deletes the stopped VM. This host only starts it.

  lab kernels run --task TASK --regime R   a new run, its kernels captured and timed at regime R's load
  lab kernels run --task engine:USD[:decode|prefill[:LOADS]] --regime R   agents on the target engine's program
                                                   with a budget of USD, serving regime R's corpus, scored on
                                                   its decode steps or on the steps that prefill, under LOADS
                                                   requests in flight (`16,32,64`; 1, 16, 64 and 256 when not given)
  lab kernels run --run RUN            the stopped run RUN again, from its last saved generation
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid

from lab.kernels import run as runs
from lab.kernels.run import launch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab kernels run", description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", help="the region to search: region:FIRST:LAST; or engine:USD")
    g.add_argument("--run", help="a stopped run to go on with")
    ap.add_argument("--regime", help="the regime whose load the kernels are captured and timed at (a new run)")
    a = ap.parse_args(argv)
    missing = launch.missing()
    if missing:
        print("lab kernels run: nothing was started.\n" + "\n".join(f"- {x}" for x in missing), file=sys.stderr)
        return 2
    from lab.infra.cloud import vm
    from lab.records.remote import open_remote
    v = vm.VM()
    if a.run:
        st = runs.state(open_remote(), a.run)
        if st is None or st["state"] == "done":
            print(f"lab kernels run: {a.run} is {'not in the store' if st is None else 'done'}", file=sys.stderr)
            return 2
        run, regime = a.run, st["regime"]
        try:
            plan = runs.plan(st["task"], regime)
        except ValueError as e:
            print(f"lab kernels run: {e}", file=sys.stderr)
            return 2
        v = vm.VM(name=st["vm"])
        record = v.provider.get(v.name)
        if record is not None and record.state == "running":
            print(f"lab kernels run: {v.name} is running {a.run}: `lab kernels status --run {a.run}` reads it",
                  file=sys.stderr)
            return 2
    else:
        from lab.kernels.evolve.run import task_name
        from lab.kernels.tasks import pipeline
        try:
            if a.task.split(":")[0] not in runs.OWN:
                task_name(a.task)
            pipeline.specs((a.regime,))
            plan = runs.plan(a.task, a.regime)
        except (argparse.ArgumentTypeError, ValueError) as e:
            print(f"lab kernels run: {e}", file=sys.stderr)
            return 2
        last = runs.last_run(open_remote())
        st = runs.state(open_remote(), last) if last else None
        if st is not None and launch.tidy(v, st):
            print(f"deleted {v.name}, the VM of the ended run {last}", flush=True)
        if v.provider.get(v.name) is not None:
            print(f"lab kernels run: nothing was started. A VM named {v.name} already exists: `lab vm stop` deletes "
                  "it, or set LAB_VM to another name.", file=sys.stderr)
            return 2
        run = f"kgen-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    launch.go(v, run, **plan)
    print(f"{run}: running on {v.name}; `lab kernels status --run {run}` reads it. The VM stops itself at the end; "
          "`lab kernels status` then deletes it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
