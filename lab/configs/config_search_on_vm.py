"""The config search on this VM: started detached by `lab configs run` with the secrets as JSON on stdin; it stops
the VM at its end.

  python -m lab.configs.config_search_on_vm --run RUN --task TASK.toml [--n N|loop] [--budget USD] [--grid autotune] --vm NAME --instance ID
                            --deadline EPOCH  < env.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import replace

from lab.loop import record
from evals.targets import engine_paths

MARGIN_S = 600.0        # the deadline's stop starts this long before the deadline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.configs.config_search_on_vm", description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", required=True, help="config task TOML, relative to this repo")
    ap.add_argument("--n")
    ap.add_argument("--budget", type=float)
    ap.add_argument("--grid", choices=("autotune",))
    ap.add_argument("--vm", required=True)
    ap.add_argument("--instance", required=True, help="this VM's instance id, which it stops at the end")
    ap.add_argument("--deadline", type=float, required=True, help="epoch seconds by which the VM is stopped")
    a = ap.parse_args(argv)
    os.environ.update(json.loads(sys.stdin.read() or "{}"))       # the secrets: in this process's memory only
    from evals.targets import target_spec
    from lab.budget import gpu_rate
    from lab.configs import config_search
    from lab.configs.propose import Proposer
    from lab.configs.launch_config_search import inputs_prefix
    from lab.configs.server import Server
    from lab.configs.config_search_task import Task
    from lab.engine_evaluator import Evaluator, Metrics
    from whetstone.gpu import providers
    from lab.kernels.run.kernel_search_on_vm import detach
    from lab.loop.run_turns import plan
    from whetstone.records import sync
    from whetstone.records import ledger
    from whetstone.records.remote import open_remote
    remote, provider = open_remote(), providers.load(os.environ.get("WHETSTONE_VM_PROVIDER", "nebius"))
    work = engine_paths.ENV_ROOT / "local" / "runs" / "configs" / a.run
    work.mkdir(parents=True, exist_ok=True)
    if detach(work / "job.log"):
        print(f"started {a.run}", flush=True)
        return 0
    stop = lambda: provider.stop_id(a.instance)                    # noqa: E731

    def deadline() -> None:
        try:
            record.record(remote, a.run, {"state": "stopped", "reason": "deadline reached", "vm": a.vm})
        finally:
            stop()
    timer = threading.Timer(max(0.0, a.deadline - MARGIN_S - time.time()), deadline)
    timer.daemon = True
    timer.start()
    try:
        sync.pull_ledger(ledger.ROOT, remote)
        for key in remote.keys(inputs_prefix(a.run)):            # the task, target and traffic, by the store
            remote.get(key, engine_paths.ENV_ROOT / key.removeprefix(inputs_prefix(a.run)))
        t, task = target_spec.load(), Task.parse(engine_paths.ENV_ROOT / a.task, engine_paths.ENV_ROOT)
        if task.space.flags:                      # every flag of the image served, as the engine's own help lists them
            out = subprocess.run(task.space.flags.format(image=task.image or task.space.image), shell=True,
                                 capture_output=True, text=True, check=True).stdout
            task = replace(task, space=task.space.with_flags(out))
        task, grid = config_search.autotune(task) if a.grid else (task, None)
        ref = f"references/{t.reference_dir.name}/"     # built once per model, then kept in the store
        if not target_spec.reference_complete(t.reference_dir):
            for key in sorted(remote.keys(ref), key=lambda k: k.endswith("meta.json")):     # meta.json last: complete
                remote.get(key, t.reference_dir / key.removeprefix(ref))
        if not target_spec.reference_complete(t.reference_dir):
            from lab.gate.correctness import hf
            from lab.infra.runner import worker
            env = {"LAB_TARGET": os.environ["LAB_TARGET"], "LAB_ENGINE_REPO": str(engine_paths.repo())}
            hf.build(t.reference_dir, t.tasks, worker.Remote([], str(engine_paths.ENV_ROOT), engine_paths.python(), env, sudo=True))
            for p in sorted(t.reference_dir.iterdir(), key=lambda p: p.name == "meta.json"):
                remote.put(ref + p.name, p)
        from lab.kernels.kernel_search_llm import Claude
        o = task.goal
        gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.splitlines()
        proposer = Proposer(Claude(), task.space, {
            "model": t.model, "gpus": gpus,
            "objective": {"metric": o.metric, "unit": o.unit, "better": o.better, "regime": o.regime},
            "limits": {"ttft_s": t.conversational.ttft_s, "tpot_s": t.conversational.tpot_s, "at": "p99"}})
        sp = task.space
        evaluator = Evaluator(task.goal, t, sp.api, Metrics(sp.metrics, sp.metrics_prefix))
        args = (plan(a.run, a.n, a.budget, gpu_rate()[0], a.vm), task,
                config_search.Parts(Server(task, t), evaluator, proposer, stop), remote, work)
    except BaseException as e:                   # noqa: BLE001  the VM is stopped whatever happened
        traceback.print_exc()
        record.finish(remote, a.run, {"state": "failed", "reason": f"{type(e).__name__}: {e}"[-2000:], "vm": a.vm},
                      [], stop)
        return 0
    try:
        config_search.run(*args, grid=grid)
    except BaseException:                        # noqa: BLE001  the search finished the run and stopped the VM
        traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
