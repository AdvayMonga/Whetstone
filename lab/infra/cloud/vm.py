"""The lab's GPU VM (whetstone.gpu.vm), carrying two trees (the engine in LAB_VM_DIR, this environment in
LAB_VM_ENV_DIR)."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from evals.targets import engine_paths
from whetstone.gpu import vm as gpu_vm
from whetstone.gpu.providers import ProviderError, Record, env_field, pricing

MAX_MINUTES = 12 * 60    # a started VM is deleted this long after `lab vm start`
SETUP = "lab/infra/cloud/vm-setup.sh"


@dataclass(frozen=True)
class VM(gpu_vm.VM):
    """The lab's VM: the engine's tree and this environment's on it."""
    remote_dir: str = env_field("LAB_VM_DIR", "~/inference-server")       # the engine, with its venv
    env_dir: str = env_field("LAB_VM_ENV_DIR", "~/Whetstone")             # this environment


def push(vm: VM, record: Record) -> None:
    """Both working trees (push_tree), plus the held-out traces and the target's correctness reference when it is
    complete here (so the VM need not rebuild it)."""
    gpu_vm.push_tree(vm, record, engine_paths.repo(), vm.remote_dir)
    gpu_vm.push_tree(vm, record, engine_paths.ENV_ROOT, vm.env_dir, also=("evals/traces/*/heldout.jsonl",))
    if (rel := target_rel()) and rel.startswith("local/"):     # a customer's target: gitignored, so pushed by name
        gpu_vm.ssh(vm, record, f"mkdir -p {vm.env_dir}/{Path(rel).parent.as_posix()}")
        gpu_vm._rsync(vm, str(engine_paths.ENV_ROOT / rel), f"{gpu_vm.ssh_target(vm, record)}:{vm.env_dir}/{rel}")
    from evals.targets import target_spec
    ref = target_spec.load().reference_dir
    if target_spec.reference_complete(ref) and ref.resolve().is_relative_to(engine_paths.ENV_ROOT):
        rel = ref.resolve().relative_to(engine_paths.ENV_ROOT).as_posix()
        gpu_vm.ssh(vm, record, f"mkdir -p {vm.env_dir}/{rel}")
        gpu_vm._rsync(vm, f"{ref}/", f"{gpu_vm.ssh_target(vm, record)}:{vm.env_dir}/{rel}/")


def target_rel() -> str | None:
    """LAB_TARGET relative to this environment when it is inside it; the VM's commands get it so."""
    spec = os.environ.get("LAB_TARGET")
    p = Path(spec).resolve() if spec else None
    return p.relative_to(engine_paths.ENV_ROOT).as_posix() if p and p.is_relative_to(engine_paths.ENV_ROOT) else None


def collect(vm: VM, record: Record) -> None:
    """Bring a lab run home: its ledger merged into this one, its run dirs, then pushed to the store when LAB_STORE
    is set."""
    from whetstone.records import ledger
    staging = Path(tempfile.mkdtemp(prefix="vm-ledger-"))
    try:
        gpu_vm.fetch(vm, record, "local/ledger", staging, vm.env_dir, "--exclude=index/")
        print(f"[lab.infra.cloud.vm] merged {ledger.merge(staging, ledger.ROOT)} ledger records", file=sys.stderr)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    gpu_vm.fetch(vm, record, "local/runs", engine_paths.ENV_ROOT / "local" / "runs", vm.env_dir,
          "--exclude=workspace/", "--exclude=pristine/", "--exclude=base-tree-*/", "--exclude=scratch/")
    if os.environ.get("LAB_STORE"):
        from whetstone.records import sync
        from whetstone.records.remote import open_remote
        print(f"[lab.infra.cloud.vm] stored {sync.push(ledger.ROOT, open_remote(), runs=engine_paths.ENV_ROOT / 'local' / 'runs')}",
              file=sys.stderr)


def local_sha() -> str | None:
    """The engine working tree's HEAD, shipped to the VM as ENGINE_GIT_SHA."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=engine_paths.repo(), capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() or None


def setup_script() -> str:
    """The setup script the target names for its own engine, else this environment's."""
    from evals.targets import target_spec
    try:
        return target_spec.load().raw.get("agents", {}).get("setup", SETUP)
    except target_spec.NoTarget:
        return SETUP


def setup(vm: VM, script: str | None = None) -> int:
    """`script` of this environment on the VM, given the engine tree: the target's own, or vm-setup.sh (the engine's
    venv, the weights, the GPU's counters)."""
    return run(vm, f"bash {vm.env_dir}/{script or setup_script()} {vm.remote_dir}")


def restart(vm: VM) -> bool:
    """A VM that stopped under a session (a spot VM preempted) started and set up again, within the deadline it
    had; False when it did not stop, is gone, or has under a minute left. One that stops again in setup is deleted."""
    if gpu_vm.left_s(vm) < 60 or not gpu_vm._lost(vm) or vm.provider.get(vm.name) is None:
        return False
    if setup(vm) == 0:
        return True
    record = vm.provider.get(vm.name)
    if record is not None and record.state != "running":
        gpu_vm.stop(vm)
    return False


def run(vm: VM, command: str, *, fetch_dir: str | None = None, local: Path | None = None,
        push_tree: bool = True, where: str = "engine", keep: bool = True) -> int:
    """On a VM armed by `lab vm start`: push both trees, run `command` in the engine dir (or `where="env"`: this
    environment's) with the engine's venv on PATH for at most the time left to the deadline, fetch `fetch_dir` from
    that dir, then leave it running. `keep=False` deletes it; a VM stopped under the command keeps its disk."""
    minutes = int(gpu_vm.left_s(vm) // 60)
    if minutes < 1:
        raise ProviderError(f"{vm.name} is not armed: `lab vm start` arms it")
    record = gpu_vm.start(vm)
    gpu_vm.wait_ssh(vm, record)
    if push_tree:
        push(vm, record)
    sha = local_sha()
    env = (f"ENGINE_GIT_SHA={sha} " if sha else "") + (f"LAB_TARGET={rel} " if (rel := target_rel()) else "")
    t0 = time.monotonic()
    cwd = vm.env_dir if where == "env" else vm.remote_dir
    venv_bin = vm.remote_dir.replace("~", "$HOME", 1) + "/.venv/bin"      # no tilde expansion inside quotes
    lab_bin = vm.env_dir.replace("~", "$HOME", 1) + "/bin"                # `lab`, run with the engine's python
    try:
        out = gpu_vm.ssh(vm, record, f'cd {cwd} && {env}PATH="{lab_bin}:{venv_bin}:$PATH" timeout --signal=TERM --kill-after=60 '
                              f'{minutes}m {command}', check=False, timeout_s=minutes * 60 + 300)
        code = out.returncode
    except subprocess.TimeoutExpired:
        code = 124
    print(f"[lab.infra.cloud.vm] exit {code} after {time.monotonic() - t0:.0f}s on {vm.name}"
          + (" (reached the deadline)" if code == 124 else ""), file=sys.stderr)
    lost = code == 255 and gpu_vm._lost(vm)
    if lost:
        again = f"run --no-push --fetch {fetch_dir} true" if fetch_dir and where != "env" else "run --env --no-push true"
        print(f"[lab.infra.cloud.vm] {vm.name} stopped under the command (preempted, or stopped from outside); its disk is kept: "
              f"`lab vm start` restarts it, then `lab vm {again}` brings the results home",
              file=sys.stderr)
    if fetch_dir and not lost:
        try:
            gpu_vm.fetch(vm, record, fetch_dir, local or engine_paths.ENV_ROOT / "local" / "runs", base=cwd)
        except ProviderError as e:
            print(f"[lab.infra.cloud.vm] fetch failed: {e}", file=sys.stderr)
    if where == "env" and not lost:
        try:
            collect(vm, record)
        except Exception as e:                  # never skip the stop below over a failed copy
            print(f"[lab.infra.cloud.vm] collect failed: {e}", file=sys.stderr)
    if lost:
        gpu_vm.stop(vm, keep_disk=True)
    elif not keep:
        gpu_vm.stop(vm)
        print(f"[lab.infra.cloud.vm] {vm.name} deleted (billing ended)", file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("(")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="state, type and ip")
    st = sub.add_parser("start", help="create or start, wait for ssh, arm the auto-stop: the VM is deleted 12 hours later")
    st.add_argument("--on-demand", action="store_true", help="create it at the on-demand price (default: spot)")
    sp = sub.add_parser("stop", help="delete the VM and its disk: billing ends")
    sp.add_argument("--keep-disk", action="store_true", help="stop the VM and keep its disk (the disk stays billed)")
    sub.add_parser("types", help="what the account can rent right now")
    sub.add_parser("setup", help="run the target's setup script on the VM, or lab/infra/cloud/vm-setup.sh (builds the engine's venv)")
    r = sub.add_parser("run", help="push both trees, run a command within the VM's time left, fetch an output dir; "
                                   "the VM stays running")
    r.add_argument("--stop", dest="keep", action="store_false", help="delete the VM and its disk afterwards")
    r.add_argument("--fetch", help="remote dir, relative to the repo, to bring back")
    r.add_argument("--local", help="where to put it (default local/runs)")
    r.add_argument("--no-push", action="store_true")
    r.add_argument("--env", action="store_true", help="run in this environment's dir instead of the engine's")
    r.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    vm = VM()
    p = vm.provider

    if args.cmd == "status":
        record = p.get(vm.name)
        if record is None:
            print(f"{vm.name}: absent (would create {p.type} on {type(p).__name__.lower()})")
        else:
            print(f"{vm.name}: {record.state} {record.type} {record.ip or ''} [{record.detail}]")
        return 0
    if args.cmd == "start":
        record = p.get(vm.name)
        if record is not None and record.spot is not None and record.spot == args.on_demand:
            raise ProviderError(f"{vm.name} was created {pricing(record.spot)}; pricing is fixed at create: "
                                "`lab vm stop` deletes it")
        record = gpu_vm.start(vm, spot=not args.on_demand)
        gpu_vm.wait_ssh(vm, record)
        gpu_vm.arm(vm, record, MAX_MINUTES)
        print(gpu_vm.ssh_target(vm, record))
        return 0
    if args.cmd == "stop":
        gpu_vm.stop(vm, keep_disk=args.keep_disk)
        print(f"{vm.name}: stopped, its disk is kept and still billed" if args.keep_disk else
              f"{vm.name}: deleted, billing ended")
        return 0
    if args.cmd == "types":
        print(p.types(), end="")
        return 0
    if args.cmd == "setup":
        code = setup(vm)
        try:                                   # fetch the measured peaks
            gpu_vm.fetch(vm, p.get(vm.name), "lab/infra/calibration/peaks", engine_paths.ENV_ROOT / "lab" / "infra" / "calibration" / "peaks", base=vm.env_dir)
        except ProviderError as e:
            print(f"[lab.infra.cloud.vm] peaks not fetched: {e}", file=sys.stderr)
        return code
    words = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not words:
        ap.error("run needs a command")
    return run(vm, " ".join(shlex.quote(w) for w in words), fetch_dir=args.fetch,
               local=Path(args.local) if args.local else None, push_tree=not args.no_push,
               where="env" if args.env else "engine", keep=args.keep)


if __name__ == "__main__":
    raise SystemExit(main())
