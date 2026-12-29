"""One persistent GPU VM on the chosen cloud, carrying two trees (the engine in LAB_VM_DIR, this environment in
LAB_VM_ENV_DIR)."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from evals.targets import engine_paths
from lab.infra.cloud import providers
from lab.infra.cloud.providers import Provider, ProviderError, Record, env_field, pricing

KNOWN_HOSTS_DIR = Path.home() / ".cache" / "inference-server-lab"
POLL_S = 5.0             # between state and ssh probes
LOST_WAIT_S = 60.0       # after ssh drops: seconds to wait for the provider to report the VM stopped
START_TIMEOUT_S = 900.0
STOP_TIMEOUT_S = 600.0
STOP_TRIES = 3           # provider calls of a stop, before its error is raised
SSH_TIMEOUT_S = 300.0
MAX_MINUTES = 12 * 60    # a started VM is deleted this long after `lab vm start`
SETUP = "lab/infra/cloud/vm-setup.sh"
STATE = "~/.whetstone"    # on the VM: what each push carried, and `lab gpu`'s own files


@dataclass(frozen=True)
class VM:
    """Read from env at construction. The provider supplies the GPU type, the image and the login user."""
    name: str = env_field("LAB_VM", "lab-gpu")
    keyfile: str = env_field("LAB_VM_KEYFILE", "~/.ssh/lab_ed25519.pub")   # must be passphrase-free
    remote_dir: str = env_field("LAB_VM_DIR", "~/inference-server")       # the engine, with its venv
    env_dir: str = env_field("LAB_VM_ENV_DIR", "~/Whetstone")             # this environment
    provider: Provider = field(default_factory=lambda: providers.load(os.environ.get("LAB_VM_PROVIDER", "nebius")))

    @property
    def login(self) -> str:
        return self.provider.default_user

    @property
    def known_hosts(self) -> Path:
        """This VM's own known_hosts file."""
        return KNOWN_HOSTS_DIR / f"{self.name}.known_hosts"

    @property
    def ssh_opts(self) -> list[str]:
        identity = os.path.expanduser(self.keyfile.removesuffix(".pub"))   # the private half of the uploaded key
        return ["-i", identity, "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                "-o", f"UserKnownHostsFile={self.known_hosts}"]


def _wait(vm: VM, wanted: str, timeout_s: float) -> Record:
    """Poll until the provider reports `wanted` (`running` also needs a public ip); ProviderError on timeout."""
    deadline = time.monotonic() + timeout_s
    while True:
        record = vm.provider.get(vm.name)
        if record is not None and record.state == wanted and (wanted != "running" or record.ip):
            return record
        if record is not None and record.state in ("error", "no_capacity"):
            raise ProviderError(f"{vm.name}: {record.detail}")
        if time.monotonic() > deadline:
            raise ProviderError(f"{vm.name} not {wanted} after {timeout_s:.0f}s "
                                f"(state: {record.detail if record else 'absent'})")
        time.sleep(POLL_S)


def start(vm: VM, spot: bool = True, account: str | None = None) -> Record:
    """The VM running: created when absent (`spot`: at the spot price, preemptible; `account`: the service account it
    acts as), started when stopped."""
    record = vm.provider.get(vm.name)
    if record is None:
        vm.known_hosts.unlink(missing_ok=True)
        vm.provider.create(vm.name, vm.keyfile, spot, account)
    elif record.state == "running" and record.ip:
        return record
    elif record.state == "stopping":
        record = _wait(vm, "stopped", STOP_TIMEOUT_S)
    if record is not None and record.state in ("stopped", "offline"):
        vm.provider.start(vm.name)
    return _wait(vm, "running", START_TIMEOUT_S)


def _watchdog_file(vm: VM) -> Path:
    return KNOWN_HOSTS_DIR / f"{vm.name}.watchdog"


def left_s(vm: VM) -> float:
    """Seconds until the armed deadline; 0 when the VM is not armed."""
    try:
        return max(0.0, float(_watchdog_file(vm).read_text().split()[1]) - time.time())
    except (OSError, IndexError, ValueError):
        return 0.0


def arm(vm: VM, record: Record, minutes: int) -> None:
    """Arm the auto-stop: a detached local watchdog that deletes the VM at the deadline, and an in-VM `shutdown -h`.
    Re-arming replaces the previous deadline."""
    disarm(vm)
    deadline = time.time() + minutes * 60
    KNOWN_HOSTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(KNOWN_HOSTS_DIR / f"{vm.name}.watchdog.log", "a") as log:
        pid = _spawn_watchdog([sys.executable, "-m", "lab.infra.cloud.vm", "watchdog", "--deadline", f"{deadline:.0f}"], log, vm)
    _watchdog_file(vm).write_text(f"{pid} {deadline:.0f}\n")
    try:
        ssh(vm, record, f"sudo shutdown -c >/dev/null 2>&1; sudo shutdown -h +{minutes} >/dev/null 2>&1 || true",
            check=False, capture=True, timeout_s=30)
    except subprocess.TimeoutExpired:
        pass
    print(f"[lab.infra.cloud.vm] {vm.name} will be deleted by {time.strftime('%H:%M', time.localtime(deadline))} "
          f"({minutes} min) unless re-armed or stopped first", file=sys.stderr)


def _spawn_watchdog(argv: list[str], log, vm: VM) -> int:
    """Start `vm`'s watchdog detached, in its own session; returns its pid."""
    env = {**os.environ, "LAB_VM": vm.name, "LAB_VM_TYPE": vm.provider.type}
    proc = subprocess.Popen(argv, cwd=engine_paths.ENV_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=log, start_new_session=True)
    return proc.pid


def disarm(vm: VM) -> None:
    f = _watchdog_file(vm)
    if f.exists():
        try:
            pid = int(f.read_text().split()[0])
            if pid != os.getpid():                 # the watchdog does not kill itself
                os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, ValueError, PermissionError):
            pass
        f.unlink()


def watchdog(deadline: float) -> int:
    """Sleep until `deadline` (epoch seconds), then delete the VM if it is still running."""
    time.sleep(max(0.0, deadline - time.time()))
    vm = VM()
    record = vm.provider.get(vm.name)
    if record is not None and record.state == "running":
        print(f"[lab.infra.cloud.vm watchdog] deadline reached: deleting {vm.name}", file=sys.stderr)
        stop(vm)
    _watchdog_file(vm).unlink(missing_ok=True)
    return 0


def stop(vm: VM, keep_disk: bool = False) -> None:
    """End billing: delete the VM and its disk; `keep_disk` stops it instead (the disk stays billed). A failed provider
    call is retried, so a passing API error does not leave the VM billing."""
    for i in range(STOP_TRIES):
        try:
            return _stop(vm, keep_disk)
        except ProviderError:
            if i == STOP_TRIES - 1:
                raise
            time.sleep(POLL_S * (i + 1))


def _stop(vm: VM, keep_disk: bool) -> None:
    disarm(vm)
    record = vm.provider.get(vm.name)
    if record is None:
        return
    if keep_disk:
        if record.state == "stopped":
            return
        if record.state != "stopping":
            vm.provider.stop(vm.name)
        _wait(vm, "stopped", STOP_TIMEOUT_S)
        return
    vm.provider.delete(vm.name)
    deadline = time.monotonic() + STOP_TIMEOUT_S
    while vm.provider.get(vm.name) is not None:
        if time.monotonic() > deadline:
            raise ProviderError(f"{vm.name} still exists {STOP_TIMEOUT_S:.0f}s after delete")
        time.sleep(POLL_S)
    vm.known_hosts.unlink(missing_ok=True)


def ssh_target(vm: VM, record: Record) -> str:
    if not record.ip:
        raise ProviderError(f"{vm.name} has no public ip yet ({record.detail})")
    return f"{vm.login}@{record.ip}"


def ssh(vm: VM, record: Record, command: str, *, check: bool = True, capture: bool = False,
        timeout_s: float | None = None) -> subprocess.CompletedProcess:
    vm.known_hosts.parent.mkdir(parents=True, exist_ok=True)
    out = subprocess.run(["ssh", *vm.ssh_opts, ssh_target(vm, record), command], text=True,
                         capture_output=capture, timeout=timeout_s)
    if check and out.returncode != 0:
        raise ProviderError(f"ssh {command!r} exited {out.returncode}"
                            + (f": {out.stderr.strip()}" if capture else ""))
    return out


def wait_ssh(vm: VM, record: Record) -> None:
    deadline = time.monotonic() + SSH_TIMEOUT_S
    last = ""
    while True:
        try:
            out = ssh(vm, record, "true", check=False, capture=True, timeout_s=15)
            if out.returncode == 0:
                return
            last = out.stderr.strip().splitlines()[-1] if out.stderr.strip() else f"exit {out.returncode}"
        except subprocess.TimeoutExpired:
            last = "connect timeout"
        if time.monotonic() > deadline:
            raise ProviderError(f"no ssh to {ssh_target(vm, record)} after {SSH_TIMEOUT_S:.0f}s: {last}")
        time.sleep(POLL_S)


def _rsync(vm: VM, *args: str) -> None:
    out = subprocess.run(["rsync", "-az", "-e", f"ssh {shlex.join(vm.ssh_opts)}", *args],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise ProviderError(f"rsync {args[-2]} -> {args[-1]}: {out.stderr.strip()}")


def files(root: Path, also: tuple[str, ...] = ()) -> list[str]:
    """What a push of `root` carries: the files git tracks or would add (without git: every file outside .venv and
    local/runs), and the globs `also`; never .env, .git or .claude (agent worktrees)."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True)
    names = out.stdout.splitlines() if out.returncode == 0 else [
        n for n in (f.relative_to(root).as_posix() for f in root.rglob("*"))
        if not n.startswith((".venv/", "local/runs/")) and "__pycache__/" not in n]
    names += [f.relative_to(root).as_posix() for glob in also for f in root.glob(glob)]
    return sorted({n for n in names if n != ".env" and not n.startswith((".git/", ".claude/")) and (root / n).is_file()})


def push_tree(vm: VM, record: Record, root: Path, remote: str, also: tuple[str, ...] = ()) -> None:
    """`root`'s files to `remote` on the VM. What is already there stays (what a job built or wrote), except files an
    earlier push carried and this one lacks. No `rsync --delete`: with a .gitignore filter, openrsync deletes the
    ignored dirs on the receiver."""
    target = ssh_target(vm, record)
    old = f"{STATE}/files-{remote.strip('~/').replace('/', '-')}"
    with tempfile.TemporaryDirectory() as d:
        listing = Path(d) / f"{Path(old).name}.new"
        listing.write_text("".join(f"{n}\n" for n in files(root, also)))
        _rsync(vm, f"--files-from={listing}", f"{root}/", f"{target}:{remote}/")
        _rsync(vm, str(listing), f"{target}:{STATE}/")
    ssh(vm, record, f"test -f {old} && LC_ALL=C comm -23 {old} {old}.new | tr '\\n' '\\0' "
                    f"| (cd {remote} && xargs -0 rm -f); mv {old}.new {old}")


def push(vm: VM, record: Record) -> None:
    """Both working trees (push_tree), plus the held-out traces and the target's correctness reference when it is
    complete here (so the VM need not rebuild it)."""
    push_tree(vm, record, engine_paths.repo(), vm.remote_dir)
    push_tree(vm, record, engine_paths.ENV_ROOT, vm.env_dir, also=("evals/traces/*/heldout.jsonl",))
    if (rel := target_rel()) and rel.startswith("local/"):     # a customer's target: gitignored, so pushed by name
        ssh(vm, record, f"mkdir -p {vm.env_dir}/{Path(rel).parent.as_posix()}")
        _rsync(vm, str(engine_paths.ENV_ROOT / rel), f"{ssh_target(vm, record)}:{vm.env_dir}/{rel}")
    from evals.targets import target_spec
    ref = target_spec.load().reference_dir
    if target_spec.reference_complete(ref) and ref.resolve().is_relative_to(engine_paths.ENV_ROOT):
        rel = ref.resolve().relative_to(engine_paths.ENV_ROOT).as_posix()
        ssh(vm, record, f"mkdir -p {vm.env_dir}/{rel}")
        _rsync(vm, f"{ref}/", f"{ssh_target(vm, record)}:{vm.env_dir}/{rel}/")


def target_rel() -> str | None:
    """LAB_TARGET relative to this environment when it is inside it; the VM's commands get it so."""
    spec = os.environ.get("LAB_TARGET")
    p = Path(spec).resolve() if spec else None
    return p.relative_to(engine_paths.ENV_ROOT).as_posix() if p and p.is_relative_to(engine_paths.ENV_ROOT) else None


def fetch(vm: VM, record: Record, remote: str, local: Path, base: str | None = None, *extra: str) -> None:
    """`remote` is relative to `base` on the VM (default the engine dir)."""
    local.mkdir(parents=True, exist_ok=True)
    _rsync(vm, *extra, f"{ssh_target(vm, record)}:{base or vm.remote_dir}/{remote}/", f"{local}/")


def collect(vm: VM, record: Record) -> None:
    """Bring a lab run home: its ledger merged into this one, its run dirs, then pushed to the store when LAB_STORE
    is set."""
    from lab.records import ledger
    staging = Path(tempfile.mkdtemp(prefix="vm-ledger-"))
    try:
        fetch(vm, record, "local/ledger", staging, vm.env_dir, "--exclude=index/")
        print(f"[lab.infra.cloud.vm] merged {ledger.merge(staging, ledger.ROOT)} ledger records", file=sys.stderr)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    fetch(vm, record, "local/runs", engine_paths.ENV_ROOT / "local" / "runs", vm.env_dir,
          "--exclude=workspace/", "--exclude=pristine/", "--exclude=base-tree-*/", "--exclude=scratch/")
    if os.environ.get("LAB_STORE"):
        from lab.records import sync
        from lab.records.remote import open_remote
        print(f"[lab.infra.cloud.vm] stored {sync.push(ledger.ROOT, open_remote(), runs=engine_paths.ENV_ROOT / 'local' / 'runs')}",
              file=sys.stderr)


def local_sha() -> str | None:
    """The engine working tree's HEAD, shipped to the VM as ENGINE_GIT_SHA."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=engine_paths.repo(), capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() or None


def _lost(vm: VM) -> bool:
    """Whether the VM stopped under a dropped ssh session; False when still running or the provider cannot say."""
    deadline = time.monotonic() + LOST_WAIT_S
    while True:
        try:
            record = vm.provider.get(vm.name)
        except ProviderError as e:
            print(f"[lab.infra.cloud.vm] state after the dropped session unknown: {e}", file=sys.stderr)
            return False
        if record is None or record.state in ("stopped", "stopping"):
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(POLL_S)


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
    if left_s(vm) < 60 or not _lost(vm) or vm.provider.get(vm.name) is None:
        return False
    if setup(vm) == 0:
        return True
    record = vm.provider.get(vm.name)
    if record is not None and record.state != "running":
        stop(vm)
    return False


def run(vm: VM, command: str, *, fetch_dir: str | None = None, local: Path | None = None,
        push_tree: bool = True, where: str = "engine", keep: bool = True) -> int:
    """On a VM armed by `lab vm start`: push both trees, run `command` in the engine dir (or `where="env"`: this
    environment's) with the engine's venv on PATH for at most the time left to the deadline, fetch `fetch_dir` from
    that dir, then leave it running. `keep=False` deletes it; a VM stopped under the command keeps its disk."""
    minutes = int(left_s(vm) // 60)
    if minutes < 1:
        raise ProviderError(f"{vm.name} is not armed: `lab vm start` arms it")
    record = start(vm)
    wait_ssh(vm, record)
    if push_tree:
        push(vm, record)
    sha = local_sha()
    env = (f"ENGINE_GIT_SHA={sha} " if sha else "") + (f"LAB_TARGET={rel} " if (rel := target_rel()) else "")
    t0 = time.monotonic()
    cwd = vm.env_dir if where == "env" else vm.remote_dir
    venv_bin = vm.remote_dir.replace("~", "$HOME", 1) + "/.venv/bin"      # no tilde expansion inside quotes
    lab_bin = vm.env_dir.replace("~", "$HOME", 1) + "/bin"                # `lab`, run with the engine's python
    try:
        out = ssh(vm, record, f'cd {cwd} && {env}PATH="{lab_bin}:{venv_bin}:$PATH" timeout --signal=TERM --kill-after=60 '
                              f'{minutes}m {command}', check=False, timeout_s=minutes * 60 + 300)
        code = out.returncode
    except subprocess.TimeoutExpired:
        code = 124
    print(f"[lab.infra.cloud.vm] exit {code} after {time.monotonic() - t0:.0f}s on {vm.name}"
          + (" (reached the deadline)" if code == 124 else ""), file=sys.stderr)
    lost = code == 255 and _lost(vm)
    if lost:
        again = f"run --no-push --fetch {fetch_dir} true" if fetch_dir and where != "env" else "run --env --no-push true"
        print(f"[lab.infra.cloud.vm] {vm.name} stopped under the command (preempted, or stopped from outside); its disk is kept: "
              f"`lab vm start` restarts it, then `lab vm {again}` brings the results home",
              file=sys.stderr)
    if fetch_dir and not lost:
        try:
            fetch(vm, record, fetch_dir, local or engine_paths.ENV_ROOT / "local" / "runs", base=cwd)
        except ProviderError as e:
            print(f"[lab.infra.cloud.vm] fetch failed: {e}", file=sys.stderr)
    if where == "env" and not lost:
        try:
            collect(vm, record)
        except Exception as e:                  # never skip the stop below over a failed copy
            print(f"[lab.infra.cloud.vm] collect failed: {e}", file=sys.stderr)
    if lost:
        stop(vm, keep_disk=True)
    elif not keep:
        stop(vm)
        print(f"[lab.infra.cloud.vm] {vm.name} deleted (billing ended)", file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("(")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="state, type and ip")
    st = sub.add_parser("start", help="create or start, wait for ssh, arm the auto-stop: the VM is deleted 12 hours later")
    st.add_argument("--on-demand", action="store_true", help="create it at the on-demand price (default: spot)")
    wd = sub.add_parser("watchdog", help="(internal) stop the VM at --deadline if still running")
    wd.add_argument("--deadline", type=float, required=True)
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
        record = start(vm, spot=not args.on_demand)
        wait_ssh(vm, record)
        arm(vm, record, MAX_MINUTES)
        print(ssh_target(vm, record))
        return 0
    if args.cmd == "watchdog":
        return watchdog(args.deadline)
    if args.cmd == "stop":
        stop(vm, keep_disk=args.keep_disk)
        print(f"{vm.name}: stopped, its disk is kept and still billed" if args.keep_disk else
              f"{vm.name}: deleted, billing ended")
        return 0
    if args.cmd == "types":
        print(p.types(), end="")
        return 0
    if args.cmd == "setup":
        code = setup(vm)
        try:                                   # fetch the measured peaks
            fetch(vm, p.get(vm.name), "lab/infra/calibration/peaks", engine_paths.ENV_ROOT / "lab" / "infra" / "calibration" / "peaks", base=vm.env_dir)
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
