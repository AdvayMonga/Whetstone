"""A job of any repo's whetstone.toml on a GPU VM: start, push the repo, set up, run, fetch, delete.

  lab gpu [--keep] JOB            from the repo's root; no JOB lists them
  lab gpu [--sandbox] exec CMD... an ad hoc command in the repo's tree; the VM stays running
  lab gpu ssh                     a shell in the repo's tree; the VM stays running
  lab gpu stop                    delete the VM: billing ends

whetstone.toml:
  name = "myrepo"                       # the VM is lab-NAME, the tree ~/NAME (default: the directory's name)
  secrets = ["HF_TOKEN"]                # names; values from the environment or the repo's .env, exported on the VM
  [vm]     type = "platform/preset"     # default: the provider's; `lab vm types` lists them
           spot = true                  # default
           max_hours = 4                # default; the VM is deleted this long after the last command started
  [setup]  script = "tools/setup.sh"    # the repo's own, run in its tree after the base setup; idempotent
           models = ["org/name"]        # Hub models, each to ~/models/name
  [jobs.X] run = "..."                  # in the repo's tree, under a login shell
           fetch = "dir"                # brought back to local/runs/<time>-X-<commit>/, beside manifest.json;
                                        # gitignore it: a push deletes what the VM's tree has and this one lacks
           sandbox = true               # run in the jail: no network, no secrets, home read-only, the tree writable
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from lab.infra.cloud import vm as labvm
from lab.infra.cloud.providers import ProviderError, Record

FILE = "whetstone.toml"
BASE = Path(__file__).with_name("base-setup.sh")
JAIL = Path(__file__).parents[1] / "sandbox" / "jail.Dockerfile"
STATE = "~/.whetstone"       # on the VM: the base script, the jail's Dockerfile, the secrets, the setup markers
COMMANDS = ("exec", "ssh", "stop")


class Failed(Exception):
    """A step on the VM exited non-zero; args[0] is its exit code."""


def git(root: Path, *args: str) -> str | None:
    out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def secrets(root: Path, names: list[str]) -> dict[str, str]:
    """Each name's value from the environment, else the repo's .env."""
    env = {}
    if (root / ".env").exists():
        for line in (root / ".env").read_text().splitlines():
            key, eq, value = line.strip().partition("=")
            if eq and not key.startswith("#"):
                env[key.strip()] = value.strip().strip("'\"")
    values = {n: os.environ.get(n) or env.get(n) for n in names}
    if missing := [n for n, v in values.items() if not v]:
        raise SystemExit(f"lab gpu: secrets not in the environment or {root / '.env'}: {', '.join(missing)}")
    return values


def put_secrets(vm: labvm.VM, record: Record, values: dict[str, str]) -> None:
    """Written over ssh's stdin to a file only the login reads; never on a command line."""
    body = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in values.items())
    out = subprocess.run(["ssh", *vm.ssh_opts, labvm.ssh_target(vm, record),
                          f"mkdir -p {STATE} && umask 077 && cat > {STATE}/env"], input=body, text=True, capture_output=True)
    if out.returncode != 0:
        raise ProviderError(f"secrets not written: {out.stderr.strip()}")


def shell(vm: labvm.VM, command: str, sandbox: bool = False) -> str:
    """`command` in the repo's tree under a login shell with the secrets; `sandbox`: inside the jail instead."""
    if not sandbox:
        return f"cd {vm.remote_dir} && bash -lc {shlex.quote(f'. {STATE}/env; {command}')}"
    tree, state = (p.replace("~", "$HOME", 1) for p in (vm.remote_dir, STATE))
    return (f'cd {vm.remote_dir} && docker run --rm --init --gpus all --network none --cap-drop ALL '
            f'--security-opt no-new-privileges --shm-size 16g --user "$(id -u):$(id -g)" -e HOME="$HOME" '
            f'-v "$HOME:$HOME:ro" -v "{tree}:{tree}" --tmpfs "{state}" '
            f'-v "$(readlink -f /usr/local/cuda):/usr/local/cuda:ro" -w "{tree}" lab-jail bash -lc {shlex.quote(command)}')


def setup(vm: labvm.VM, record: Record, spec: dict, minutes: int, sandbox: bool = False) -> int:
    """The base setup then the repo's script, once per VM and per version of either."""
    labvm._rsync(vm, str(BASE), str(JAIL), f"{labvm.ssh_target(vm, record)}:{STATE}/")
    digest = hashlib.sha256(BASE.read_bytes() + JAIL.read_bytes() + json.dumps([spec, sandbox], sort_keys=True).encode())
    marker = f"{STATE}/setup-{digest.hexdigest()[:12]}"
    args = ["--sandbox"] * sandbox + [shlex.quote(m) for m in spec.get("models", [])]
    steps = [f". {STATE}/env; bash {STATE}/{BASE.name} {' '.join(args)}".rstrip()]
    if spec.get("script"):
        steps.append(shell(vm, spec["script"]))
    return labvm.ssh(vm, record, f"test -f {marker} || {{ {' && '.join(steps)} && touch {marker}; }}", check=False,
                     timeout_s=minutes * 60).returncode


def up(root: Path, cfg: dict, sandbox: bool = False) -> tuple[labvm.VM, Record, int]:
    """The VM running, armed for [vm] max_hours from now, holding this tree and the secrets, and set up."""
    spec = cfg.get("vm", {})
    minutes = int(spec.get("max_hours", 4) * 60)
    values = secrets(root, cfg.get("secrets", []))
    vm = labvm.VM()
    record = labvm.start(vm, spot=spec.get("spot", True))
    labvm.wait_ssh(vm, record)
    labvm.arm(vm, record, minutes)
    labvm._rsync(vm, "--delete", "--exclude=.git", "--exclude=.env", "--filter=:- .gitignore", f"{root}/",
                 f"{labvm.ssh_target(vm, record)}:{vm.remote_dir}/")
    put_secrets(vm, record, values)
    if (code := setup(vm, record, cfg.get("setup", {}), minutes, sandbox)) != 0:
        print(f"[lab gpu] setup failed (exit {code})", file=sys.stderr)
        raise Failed(code)
    return vm, record, minutes


def remote(vm: labvm.VM, record: Record, command: str, minutes: int, sandbox: bool) -> int:
    """`command` on the VM for at most `minutes` (the limit wraps the shell, so it also ends a jail); its exit code,
    124 at the limit."""
    cd, _, rest = shell(vm, command, sandbox).partition(" && ")
    try:
        return labvm.ssh(vm, record, f"{cd} && timeout --signal=TERM --kill-after=60 {minutes}m {rest}", check=False,
                         timeout_s=minutes * 60 + 300).returncode
    except subprocess.TimeoutExpired:
        return 124


def run(root: Path, cfg: dict, name: str, keep: bool) -> int:
    job = cfg["jobs"][name]
    sandbox = bool(job.get("sandbox"))
    kept_disk = False
    try:
        vm, record, minutes = up(root, cfg, sandbox)
        commit = git(root, "rev-parse", "HEAD")
        started = time.time()
        out = root / "local" / "runs" / f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime(started))}-{name}-{(commit or 'nogit')[:7]}"
        code = remote(vm, record, job["run"], minutes, sandbox)
        kept_disk = code == 255 and labvm._lost(vm)
        if kept_disk:
            print(f"[lab gpu] {vm.name} stopped under the job (preempted?); its disk is kept: `lab gpu {name}` runs it "
                  "again, `lab gpu stop` deletes it", file=sys.stderr)
        elif job.get("fetch"):
            try:
                labvm.fetch(vm, record, job["fetch"], out)
            except ProviderError as e:              # the manifest is still written and the VM still deleted
                print(f"[lab gpu] fetch failed: {e}", file=sys.stderr)
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps({
            "repo": cfg["name"], "job": name, "run": job["run"], "sandbox": sandbox, "commit": commit,
            "dirty": bool(git(root, "status", "--porcelain")), "vm": vm.name, "vm_type": vm.provider.type,
            "spot": cfg.get("vm", {}).get("spot", True),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "seconds": round(time.time() - started), "exit": code}, indent=2) + "\n")
        print(f"[lab gpu] exit {code}; {out}", file=sys.stderr)
        return code
    finally:
        vm = labvm.VM()
        if kept_disk:
            labvm.stop(vm, keep_disk=True)
        elif not keep:
            labvm.stop(vm)
            print(f"[lab gpu] {vm.name} deleted (billing ended)", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    command = []
    if "exec" in argv:                                   # everything after `exec` is the command
        i = argv.index("exec")
        argv, command = argv[:i + 1], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="lab gpu", description=__doc__.split("\n")[0])
    ap.add_argument("job", nargs="?", help=f"a job of {FILE}, or one of: {', '.join(COMMANDS)}")
    ap.add_argument("--keep", action="store_true", help="leave the VM running after the job (it stays billed)")
    ap.add_argument("--sandbox", action="store_true", help="exec: run the command in the jail")
    args = ap.parse_args(argv)
    root = Path.cwd()
    if not (root / FILE).exists():
        raise SystemExit(f"lab gpu: no {FILE} in {root}")
    cfg = tomllib.loads((root / FILE).read_text())
    cfg.setdefault("name", root.name)
    jobs = cfg.get("jobs", {})
    if args.job is None:
        print("\n".join(jobs))
        return 0
    if args.job not in (*jobs, *COMMANDS):
        raise SystemExit(f"lab gpu: no job {args.job!r} in {FILE}; jobs: {', '.join(jobs)}")
    if args.job == "exec" and not command:
        raise SystemExit("lab gpu: exec needs a command")
    # the environment names the VM for this process and for the watchdog it spawns
    os.environ.update({"LAB_VM": f"lab-{cfg['name']}", "LAB_VM_DIR": f"~/{cfg['name']}"})
    if "type" in cfg.get("vm", {}):
        os.environ["LAB_VM_TYPE"] = cfg["vm"]["type"]
    try:
        if args.job == "stop":
            labvm.stop(labvm.VM())
            print(f"{labvm.VM().name}: deleted, billing ended")
            return 0
        secrets(root, cfg.get("secrets", []))            # a missing one is refused before anything starts
        if args.job in jobs:
            return run(root, cfg, args.job, args.keep)
        vm, record, minutes = up(root, cfg, args.sandbox)
        stays = f"[lab gpu] {vm.name} stays running for up to {minutes} min: `lab gpu stop` deletes it"
        if args.job == "ssh":
            code = subprocess.run(["ssh", "-t", *vm.ssh_opts, labvm.ssh_target(vm, record),
                                   f"cd {vm.remote_dir} && exec bash -l"]).returncode
        else:
            code = remote(vm, record, command[0] if len(command) == 1 else shlex.join(command), minutes, args.sandbox)
        print(stays, file=sys.stderr)
        return code
    except Failed as e:
        return e.args[0]
    except ProviderError as e:
        raise SystemExit(f"lab gpu: {e}")


if __name__ == "__main__":
    raise SystemExit(main())
