"""The laptop's part of a VM run: the VM up with the lab's service account, set up, the job started there detached;
the VM of a run that ended deleted."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path

from lab.infra.cloud import vm

from whetstone.gpu import vm as gpu_vm
from evals.targets import engine_paths

SECRETS = ("ANTHROPIC_API_KEY", "LAB_STORE", "LAB_STORE_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
           "GH_TOKEN")
LAUNCH_TIMEOUT_S = 120


def missing() -> list[str]:
    """What this host needs before anything is started."""
    out = [f"{k} is not set" for k in ("ANTHROPIC_API_KEY", "LAB_STORE") if not os.environ.get(k)]
    spec = Path(os.environ.get("LAB_TARGET", "")).resolve()
    if not os.environ.get("LAB_TARGET") or not spec.is_relative_to(engine_paths.ENV_ROOT):
        out.append("LAB_TARGET must name a target spec inside this repo")
    return out


def env() -> dict:
    """What the job gets on stdin: the secrets, the target and the provider."""
    spec = Path(os.environ["LAB_TARGET"]).resolve().relative_to(engine_paths.ENV_ROOT).as_posix()
    return {**{k: os.environ[k] for k in SECRETS if os.environ.get(k)}, "LAB_TARGET": spec,
            "WHETSTONE_VM_PROVIDER": os.environ.get("WHETSTONE_VM_PROVIDER", "nebius")}


def tidy(v: gpu_vm.VM, st: dict) -> bool:
    """Delete the VM of run status `st` once the run has ended (its job stopped it); True when deleted."""
    if st["state"] == "running" or st["vm"] != v.name or v.provider.get(v.name) is None:
        return False
    gpu_vm.stop(v)
    return True


def go(v: vm.VM, run: str, job: list[str], setup: str = vm.SETUP, minutes: int = vm.MAX_MINUTES) -> None:
    """The VM running, armed for `minutes` and set up by the script `setup` (created with the service account, or a
    stopped one started) and `job` (a module and its arguments) started on it with the run, the VM, its instance and
    its deadline; a VM this call created or started is deleted when a step fails."""
    p = v.provider
    try:
        record = gpu_vm.start(v, account=p.account())
        gpu_vm.wait_ssh(v, record)
        if gpu_vm.left_s(v) < 60:
            gpu_vm.arm(v, record, minutes)
        p.allow_stop(v.name)
        if vm.setup(v, setup):
            raise RuntimeError(f"`lab vm setup` failed on {v.name}")
        record = v.provider.get(v.name)
        deadline = time.time() + gpu_vm.left_s(v)
        venv_bin = v.remote_dir.replace("~", "$HOME", 1) + "/.venv/bin"
        cmd = (f'cd {v.env_dir} && PATH="{venv_bin}:$PATH" python -m {job[0]} --run {shlex.quote(run)} '
               f'{shlex.join(job[1:])} --vm {shlex.quote(v.name)} --instance {p.instance_id(v.name)} '
               f'--deadline {deadline:.0f}')
        out = subprocess.run(["ssh", *v.ssh_opts, gpu_vm.ssh_target(v, record), cmd], input=json.dumps(env()), text=True,
                             capture_output=True, timeout=LAUNCH_TIMEOUT_S)
        if out.returncode != 0 or f"started {run}" not in out.stdout:
            raise RuntimeError(f"the job did not start on {v.name}: {(out.stderr or out.stdout).strip()[-2000:]}")
    except BaseException:
        gpu_vm.stop(v)
        raise
