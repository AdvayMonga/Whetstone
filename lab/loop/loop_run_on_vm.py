"""The run on this VM: started detached by `lab run` with the secrets as JSON on stdin; it stops the VM at its end.

  python -m lab.loop.loop_run_on_vm --run RUN --task TASK.toml [--n N|loop] [--budget USD] --commit SHA --onto BRANCH
                         --origin URL --vm NAME --instance ID --deadline EPOCH  < env.json
"""
from __future__ import annotations

import argparse
import base64
import functools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from lab.loop import run_turns, record
from lab.loop.pick import pick
from lab.loop.push import push
from lab.loop.turn import turn, way
from whetstone.records import sync
from whetstone.records import ledger
from evals.targets import engine_paths

MARGIN_S = 600.0        # the deadline's stop starts this long before the deadline
WAYS: dict = {}         # the ways a candidate is made, by `turn.way` of a gap's layer
AUTHOR = ("perf", "perf@localhost")


def git_env(token: str | None) -> dict:
    """Git settings as environment: the committer, and GitHub auth from `token`."""
    cfg = [("user.name", AUTHOR[0]), ("user.email", AUTHOR[1])]
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        cfg.append(("http.https://github.com/.extraheader", f"AUTHORIZATION: basic {basic}"))
    out = {"GIT_CONFIG_COUNT": str(len(cfg))}
    for i, (k, v) in enumerate(cfg):
        out |= {f"GIT_CONFIG_KEY_{i}": k, f"GIT_CONFIG_VALUE_{i}": v}
    return out


def prepare(repo: Path, origin: str, onto: str, commit: str) -> None:
    """Make the pushed engine tree a git repo on branch `onto` at `commit`, its origin `origin`."""
    def git(*a):
        subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True)
    shutil.rmtree(repo / ".git", ignore_errors=True)
    git("init", "-q", "-b", onto)
    git("remote", "add", "origin", origin)
    git("fetch", "-q", "--depth", "1", "origin", commit)
    git("reset", "-q", commit)


def parts(provider, instance: str) -> run_turns.Parts:
    """The loop's parts on this VM: the model's pick, WAYS, pull requests on the engine repo, this VM's stop."""
    from lab.kernels.kernel_search_llm import Claude
    return run_turns.Parts(functools.partial(pick, ask=Claude()), functools.partial(turn, ways=WAYS),
                      lambda c, body, branch, onto: push(c, body, engine_paths.repo(), branch, onto),
                      lambda: provider.stop_id(instance), lambda g: way(g.layer) in WAYS)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.loop.loop_run_on_vm", description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", required=True, help="task spec TOML, relative to this repo")
    ap.add_argument("--n")
    ap.add_argument("--budget", type=float)
    ap.add_argument("--commit", required=True, help="the engine commit the pushed tree is")
    ap.add_argument("--onto", required=True, help="the engine branch the first win's pull request targets")
    ap.add_argument("--origin", required=True, help="the engine repo's GitHub URL")
    ap.add_argument("--vm", required=True)
    ap.add_argument("--instance", required=True, help="this VM's instance id, which it stops at the end")
    ap.add_argument("--deadline", type=float, required=True, help="epoch seconds by which the VM is stopped")
    a = ap.parse_args(argv)
    os.environ.update(json.loads(sys.stdin.read() or "{}"))       # the secrets: in this process's memory only
    os.environ.update(git_env(os.environ.get("GH_TOKEN")))
    from evals.targets import target_spec
    from lab.budget import gpu_rate
    from whetstone.gpu import providers
    from lab.infra.runner import worker
    from lab.kernels.run.kernel_search_on_vm import detach
    from lab.goal import Goal
    from whetstone.records.remote import open_remote
    remote, provider = open_remote(), providers.load(os.environ.get("WHETSTONE_VM_PROVIDER", "nebius"))
    work = engine_paths.ENV_ROOT / "local" / "runs" / "loop" / a.run
    work.mkdir(parents=True, exist_ok=True)
    if detach(work / "job.log"):
        print(f"started {a.run}", flush=True)
        return 0

    def deadline() -> None:
        try:
            record.record(remote, a.run, {"state": "stopped", "reason": "deadline reached", "vm": a.vm})
        finally:
            provider.stop_id(a.instance)
    timer = threading.Timer(max(0.0, a.deadline - MARGIN_S - time.time()), deadline)
    timer.daemon = True
    timer.start()
    try:
        sync.pull_ledger(ledger.ROOT, remote)
        prepare(engine_paths.repo(), a.origin, a.onto, a.commit)
        env = {"LAB_TARGET": os.environ["LAB_TARGET"], "LAB_ENGINE_REPO": str(engine_paths.repo())}
        wk = worker.Remote([], str(engine_paths.ENV_ROOT), engine_paths.python(), env, sudo=True)
        goal = Goal.load(engine_paths.ENV_ROOT / a.task, engine_paths.ENV_ROOT)
        args = (run_turns.plan(a.run, a.n, a.budget, gpu_rate()[0], a.vm), a.task, goal, target_spec.load(), wk,
                parts(provider, a.instance), remote, work, a.onto)
    except BaseException as e:                   # noqa: BLE001  the VM is stopped whatever happened
        traceback.print_exc()
        record.finish(remote, a.run, {"state": "failed", "reason": f"{type(e).__name__}: {e}"[-2000:], "vm": a.vm},
                      [], lambda: provider.stop_id(a.instance))
        return 0
    try:
        run_turns.run(*args)
    except BaseException:                        # noqa: BLE001  the loop finished the run and stopped the VM
        traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
