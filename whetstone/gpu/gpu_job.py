"""A job of any repo's whetstone.toml on a GPU VM: start, push the repo, set up, run, fetch, delete.

  whetstone gpu [--keep] JOB            from the repo's root; no JOB lists them
  whetstone gpu --own-vm JOB            on a VM of its own, deleted after: several of these run at once
  whetstone gpu [--sandbox] exec CMD... an ad hoc command in the repo's tree; the VM stays running
  whetstone gpu ssh                     a shell in the repo's tree; the VM stays running
  whetstone gpu stop [--all]            delete the VM (--all: and the repo's own-VM runs'): billing ends
  whetstone gpu list                    every lab VM in the cloud project: state, type, minutes until its auto-delete
  whetstone gpu doctor                  what this machine and repo still need; starts nothing

exec, ssh, stop, list and doctor need no whetstone.toml: --name, --type and --hours stand in for it. From Python: `whetstone`.

whetstone.toml:
  name = "myrepo"                       # the VM is lab-NAME, the tree ~/NAME (default: the repo's directory name)
  secrets = ["HF_TOKEN"]                # names; values from the environment or the repo's .env, exported on the VM
  [vm]     type = "platform/preset"     # default: the provider's; `lab vm types` lists them
           spot = true                  # default
           max_hours = 4                # default; the VM is deleted this long after the last command started
           usd_per_hour = 3.5           # its price, for the manifest's cost (else WHETSTONE_GPU_USD_PER_HOUR; else no cost)
  [setup]  script = "tools/setup.sh"    # the repo's own, run in its tree after the base setup; idempotent
           models = ["org/name"]        # Hub models, each to ~/models/name
  [jobs.X] run = "..."                  # in the repo's tree, under a login shell
           fetch = "dir"                # brought back to local/runs/<time>-X-<commit>/, beside manifest.json

A push carries the files git tracks or would add, and removes from the VM only files an earlier push carried: what a
job builds or writes there stays. A job whose spot VM is taken away is run again from the start, once. When the cloud
has no VM to give (quota or capacity), a run waits in line for one, up to an hour.
           sandbox = true               # run in the jail: no network, no secrets, home read-only, the tree writable
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import secrets as token
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from whetstone.gpu import providers
from whetstone.gpu import vm as gpu_vm
from whetstone.gpu.providers import ProviderError, Record

FILE = "whetstone.toml"
BASE = Path(__file__).with_name("base-setup.sh")
JAIL = Path(__file__).parents[1] / "sandbox" / "jail.Dockerfile"
STATE = gpu_vm.STATE          # on the VM: the base script, the jail's Dockerfile, the secrets, the setup markers
COMMANDS = ("exec", "ssh", "stop", "list", "doctor")
FULL = re.compile(r"quota|exhausted|not enough|capacity|limit", re.I)   # the cloud has no VM to give right now
QUEUE_S, QUEUE_POLL_S = 3600.0, 60.0                                    # how long a run waits in line for one
ATTEMPTS = 2                 # a job whose VM is taken away is run again from the start, once
TRIES, WAIT_S = 5, 20.0      # a delete or a fetch the network refused is asked again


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
        raise SystemExit(f"whetstone gpu: secrets not in the environment or {root / '.env'}: {', '.join(missing)}")
    return values


def put_secrets(vm: gpu_vm.VM, record: Record, values: dict[str, str]) -> None:
    """Written over ssh's stdin to a file only the login reads; never on a command line."""
    body = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in values.items())
    out = subprocess.run(["ssh", *vm.ssh_opts, gpu_vm.ssh_target(vm, record),
                          f"mkdir -p {STATE} && umask 077 && cat > {STATE}/env"], input=body, text=True, capture_output=True)
    if out.returncode != 0:
        raise ProviderError(f"secrets not written: {out.stderr.strip()}")


def shell(vm: gpu_vm.VM, command: str, sandbox: bool = False) -> str:
    """`command` in the repo's tree under a login shell with the secrets; `sandbox`: inside the jail instead."""
    if not sandbox:
        return f"cd {vm.remote_dir} && bash -lc {shlex.quote(f'. {STATE}/env; {command}')}"
    tree, state = (p.replace("~", "$HOME", 1) for p in (vm.remote_dir, STATE))
    return (f'cd {vm.remote_dir} && docker run --rm --init --gpus all --network none --cap-drop ALL '
            f'--security-opt no-new-privileges --shm-size 16g --user "$(id -u):$(id -g)" -e HOME="$HOME" '
            f'-v "$HOME:$HOME:ro" -v "{tree}:{tree}" --tmpfs "{state}" '
            f'-v "$(readlink -f /usr/local/cuda):/usr/local/cuda:ro" -w "{tree}" lab-jail bash -lc {shlex.quote(command)}')


def setup(vm: gpu_vm.VM, record: Record, root: Path, spec: dict, minutes: int, sandbox: bool = False) -> int:
    """The base setup then the repo's script, once per VM and per version of either (the script file's own text
    included)."""
    gpu_vm._rsync(vm, str(BASE), str(JAIL), f"{gpu_vm.ssh_target(vm, record)}:{STATE}/")
    script = root / (shlex.split(spec.get("script") or "-")[0])
    digest = hashlib.sha256(BASE.read_bytes() + JAIL.read_bytes() + json.dumps([spec, sandbox], sort_keys=True).encode()
                            + (script.read_bytes() if script.is_file() else b""))
    marker = f"{STATE}/setup-{digest.hexdigest()[:12]}"
    args = ["--sandbox"] * sandbox + [shlex.quote(m) for m in spec.get("models", [])]
    steps = [f". {STATE}/env; bash {STATE}/{BASE.name} {' '.join(args)}".rstrip()]
    if spec.get("script"):
        steps.append(shell(vm, spec["script"]))
    return gpu_vm.ssh(vm, record, f"test -f {marker} || {{ {' && '.join(steps)} && touch {marker}; }}", check=False,
                     timeout_s=minutes * 60).returncode


def machine(cfg: dict, own: bool = False) -> gpu_vm.VM:
    """The repo's VM: lab-<name>, its tree ~/<name>, of [vm] type; `own`: one of its own for a single run."""
    slug = re.sub(r"[^a-z0-9]+", "-", cfg["name"].lower()).strip("-")      # a name the cloud and a shell both take
    provider = providers.load(os.environ.get("WHETSTONE_VM_PROVIDER", "nebius"))
    if "type" in cfg.get("vm", {}):
        provider = dataclasses.replace(provider, type=cfg["vm"]["type"])
    return gpu_vm.VM(name=f"lab-{slug}" + (f"-{token.token_hex(3)}" if own else ""), remote_dir=f"~/{slug}",
                    provider=provider)


def again(what: str, fn, *args, **kwargs):
    """`fn` asked up to TRIES times, WAIT_S apart, while the cloud or the network refuses."""
    for left in range(TRIES - 1, -1, -1):
        try:
            return fn(*args, **kwargs)
        except ProviderError as e:
            if not left:
                raise
            print(f"[whetstone gpu] {what} failed, asking again in {WAIT_S:.0f}s: {str(e).splitlines()[0]}", file=sys.stderr)
            time.sleep(WAIT_S)


def start(vm: gpu_vm.VM, spot: bool) -> Record:
    """The VM running; while the cloud has none to give, asked again every QUEUE_POLL_S for up to QUEUE_S."""
    deadline = time.time() + QUEUE_S
    while True:
        try:
            return gpu_vm.start(vm, spot=spot)
        except ProviderError as e:
            if not FULL.search(str(e)) or time.time() >= deadline:
                raise
            print(f"[whetstone gpu] {vm.name} waits in line for a VM: {str(e).splitlines()[0][:160]}", file=sys.stderr)
            time.sleep(QUEUE_POLL_S)


def fleet(vm: gpu_vm.VM) -> list[Record]:
    """The repo's VMs: its own and its own-VM runs'."""
    return [r for r in vm.provider.all() if re.fullmatch(re.escape(vm.name) + r"(-[0-9a-f]{6})?", r.name)]


def listing(vm: gpu_vm.VM) -> str:
    """Every lab VM in the cloud project, one per line; the minutes are known for VMs armed from this machine."""
    rows = [(r.name, r.detail, r.type, f"{gpu_vm.left_s(dataclasses.replace(vm, name=r.name)) / 60:.0f} min left")
            for r in vm.provider.all() if r.name.startswith("lab-")]
    return "\n".join("  ".join(row) for row in rows) or "no lab VMs"


def up(root: Path, cfg: dict, vm: gpu_vm.VM, sandbox: bool = False) -> tuple[Record, int]:
    """The VM running, armed for [vm] max_hours from now, holding this tree and the secrets, and set up."""
    spec = cfg.get("vm", {})
    minutes = int(spec.get("max_hours", 4) * 60)
    values = secrets(root, cfg.get("secrets", []))
    record = start(vm, spec.get("spot", True))
    gpu_vm.wait_ssh(vm, record)
    gpu_vm.arm(vm, record, minutes)
    gpu_vm.push_tree(vm, record, root, vm.remote_dir)
    put_secrets(vm, record, values)
    if (code := setup(vm, record, root, cfg.get("setup", {}), minutes, sandbox)) != 0:
        print(f"[whetstone gpu] setup failed (exit {code})", file=sys.stderr)
        raise Failed(code)
    return record, minutes


def remote(vm: gpu_vm.VM, record: Record, command: str, minutes: int, sandbox: bool) -> int:
    """`command` on the VM for at most `minutes` (the limit wraps the shell, so it also ends a jail); its exit code,
    124 at the limit."""
    cd, _, rest = shell(vm, command, sandbox).partition(" && ")
    try:
        return gpu_vm.ssh(vm, record, f"{cd} && timeout --signal=TERM --kill-after=60 {minutes}m {rest}", check=False,
                         timeout_s=minutes * 60 + 300).returncode
    except subprocess.TimeoutExpired:
        return 124


def load(root: Path) -> dict:
    """The repo's whetstone.toml, {} without one; `name` defaults to the repo's directory (a worktree's main one)."""
    cfg = tomllib.loads((root / FILE).read_text()) if (root / FILE).exists() else {}
    common = git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    cfg.setdefault("name", Path(common).parent.name if common else root.name)
    return cfg


def rate(cfg: dict) -> float | None:
    """The VM's USD per hour: [vm] usd_per_hour, else WHETSTONE_GPU_USD_PER_HOUR, else unknown."""
    value = cfg.get("vm", {}).get("usd_per_hour") or os.environ.get("WHETSTONE_GPU_USD_PER_HOUR")
    return float(value) if value else None


def run(root: Path, cfg: dict, name: str, job: dict, keep: bool, own: bool = False) -> tuple[int, Path]:
    """`job` ({run, fetch, sandbox}) under the label `name`; its exit code and its local/runs dir. Failed when the
    setup fails. `own`: on a VM of its own, always deleted."""
    sandbox = bool(job.get("sandbox"))
    vm = machine(cfg, own)
    kept_disk = False
    began = time.time()
    try:
        commit = git(root, "rev-parse", "HEAD")
        for attempt in range(1, ATTEMPTS + 1):
            record, minutes = up(root, cfg, vm, sandbox)
            started = time.time()
            code = remote(vm, record, job["run"], minutes, sandbox)
            kept_disk = code == 255 and gpu_vm._lost(vm)
            if not kept_disk:
                break
            print(f"[whetstone gpu] {vm.name} stopped under the job (preempted?)"
                  + ("; starting it and the job again" if attempt < ATTEMPTS else
                     "; its disk is kept: running it again restarts the VM, `whetstone gpu stop` deletes it"), file=sys.stderr)
        out = root / "local" / "runs" / (f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime(started))}-{name}-"
                                         f"{(commit or 'nogit')[:7]}" + (f"-{vm.name[-6:]}" if own else ""))
        if job.get("fetch") and not kept_disk:
            try:
                again("fetch", gpu_vm.fetch, vm, record, job["fetch"], out)
            except ProviderError as e:              # the manifest is still written and the VM still deleted
                print(f"[whetstone gpu] fetch failed: {e}", file=sys.stderr)
        out.mkdir(parents=True, exist_ok=True)
        usd_per_hour, vm_seconds = rate(cfg), round(time.time() - began)
        (out / "manifest.json").write_text(json.dumps({
            "repo": cfg["name"], "job": name, "run": job["run"], "sandbox": sandbox, "commit": commit,
            "dirty": bool(git(root, "status", "--porcelain")), "vm": vm.name, "vm_type": vm.provider.type,
            "spot": cfg.get("vm", {}).get("spot", True), "attempts": attempt,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "seconds": round(time.time() - started), "vm_seconds": vm_seconds,       # the job; the VM, setup included
            "cost": usd_per_hour and {"usd": round(vm_seconds / 3600 * usd_per_hour, 4), "usd_per_hour": usd_per_hour},
            "exit": code}, indent=2) + "\n")
        print(f"[whetstone gpu] exit {code}; {out}", file=sys.stderr)
        return code, out
    finally:
        if kept_disk:
            again("stop", gpu_vm.stop, vm, keep_disk=True)
        elif own or not keep:
            again("delete", gpu_vm.stop, vm)
            print(f"[whetstone gpu] {vm.name} deleted (billing ended)", file=sys.stderr)


def doctor(root: Path, cfg: dict, vm: gpu_vm.VM) -> int:
    """What this machine and repo still need before a run, each with its fix; starts nothing. 1 when something is
    missing."""
    key = Path(os.path.expanduser(vm.keyfile))
    private = key.with_suffix("") if key.suffix == ".pub" else key
    rows = [(f"{tool} on PATH", shutil.which(tool) is not None, f"install {tool}") for tool in ("ssh", "rsync")]
    plain = key.exists() and private.exists() and subprocess.run(
        ["ssh-keygen", "-y", "-P", "", "-f", str(private)], capture_output=True).returncode == 0
    rows.append((f"ssh key {key} without a passphrase", plain,
                 f"ssh-keygen -t ed25519 -N '' -f {private}   (or set WHETSTONE_VM_KEYFILE to a public key)"))
    try:
        record = vm.provider.get(vm.name)
        rows.append((f"cloud login; {vm.name} is {record.state if record else 'absent'}, type {vm.provider.type}", True, ""))
    except ProviderError as e:
        rows.append(("cloud login", False, str(e)))
    try:
        secrets(root, cfg.get("secrets", []))
        rows.append((f"secrets: {', '.join(cfg.get('secrets', [])) or 'none asked for'}", True, ""))
    except SystemExit as e:
        rows.append(("secrets", False, str(e)))
    print(f"{FILE}: " + (f"jobs {', '.join(cfg.get('jobs', {})) or 'none'}" if (root / FILE).exists()
                         else "none here; exec and ssh work without one"))
    for what, ok, fix in rows:
        print(f"{'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f"\n     fix: {fix}"))
    return 0 if all(ok for _, ok, _ in rows) else 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    command = []
    if "exec" in argv:                                   # everything after `exec` is the command
        i = argv.index("exec")
        argv, command = argv[:i + 1], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="whetstone gpu", description=__doc__.split("\n")[0])
    ap.add_argument("job", nargs="?", help=f"a job of {FILE}, or one of: {', '.join(COMMANDS)}")
    ap.add_argument("--keep", action="store_true", help="leave the VM running after the job (it stays billed)")
    ap.add_argument("--own-vm", action="store_true", help="a job on a VM of its own, deleted after: several run at once")
    ap.add_argument("--all", action="store_true", help="stop: the repo's own-VM runs' VMs too")
    ap.add_argument("--sandbox", action="store_true", help="exec: run the command in the jail")
    ap.add_argument("--name", help=f"in place of {FILE}'s name")
    ap.add_argument("--type", help=f"in place of {FILE}'s [vm] type")
    ap.add_argument("--hours", type=float, help=f"in place of {FILE}'s [vm] max_hours")
    args = ap.parse_args(argv)
    root = Path.cwd()
    cfg = load(root)
    cfg.update({"name": args.name} if args.name else {})
    cfg["vm"] = {**cfg.get("vm", {}), **({"type": args.type} if args.type else {}),
                 **({"max_hours": args.hours} if args.hours else {})}
    jobs = cfg.get("jobs", {})
    if args.job is None:
        print("\n".join(jobs))
        return 0
    if args.job not in (*jobs, *COMMANDS):
        raise SystemExit(f"whetstone gpu: no job {args.job!r} in {root / FILE}; jobs: {', '.join(jobs) or 'none'}. "
                         "`whetstone gpu exec CMD` needs no file")
    if args.job == "exec" and not command:
        raise SystemExit("whetstone gpu: exec needs a command")
    vm = machine(cfg)
    try:
        if args.job == "doctor":
            return doctor(root, cfg, vm)
        if args.job == "list":
            print(listing(vm))
            return 0
        if args.job == "stop":
            for name in ([r.name for r in fleet(vm)] if args.all else [vm.name]):
                again("delete", gpu_vm.stop, dataclasses.replace(vm, name=name))
                print(f"{name}: deleted, billing ended")
            return 0
        secrets(root, cfg.get("secrets", []))            # a missing one is refused before anything starts
        if args.job in jobs:
            return run(root, cfg, args.job, jobs[args.job], args.keep, args.own_vm)[0]
        record, minutes = up(root, cfg, vm, args.sandbox)
        stays = f"[whetstone gpu] {vm.name} stays running for up to {minutes} min: `whetstone gpu stop` deletes it"
        if args.job == "ssh":
            code = subprocess.run(["ssh", "-t", *vm.ssh_opts, gpu_vm.ssh_target(vm, record),
                                   f"cd {vm.remote_dir} && exec bash -l"]).returncode
        else:
            code = remote(vm, record, command[0] if len(command) == 1 else shlex.join(command), minutes, args.sandbox)
        print(stays, file=sys.stderr)
        return code
    except Failed as e:
        return e.args[0]
    except ProviderError as e:
        raise SystemExit(f"whetstone gpu: {e}")


if __name__ == "__main__":
    raise SystemExit(main())
