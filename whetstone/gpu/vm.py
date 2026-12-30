"""One GPU VM on the chosen cloud: its lifecycle, the auto-delete watchdog, ssh and file transfer."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from whetstone.gpu import providers
from whetstone.gpu.providers import Provider, ProviderError, Record, env_field

ROOT = Path(__file__).resolve().parents[2]    # where `python -m whetstone.gpu.vm` resolves
KNOWN_HOSTS_DIR = Path.home() / ".cache" / "inference-server-lab"
POLL_S = 5.0             # between state and ssh probes
LOST_WAIT_S = 60.0       # after ssh drops: seconds to wait for the provider to report the VM stopped
START_TIMEOUT_S = 900.0
STOP_TIMEOUT_S = 600.0
STOP_TRIES = 3           # provider calls of a stop, before its error is raised
SSH_TIMEOUT_S = 300.0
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
        pid = _spawn_watchdog([sys.executable, "-m", "whetstone.gpu.vm", "watchdog", "--deadline", f"{deadline:.0f}"], log, vm)
    _watchdog_file(vm).write_text(f"{pid} {deadline:.0f}\n")
    try:
        ssh(vm, record, f"sudo shutdown -c >/dev/null 2>&1; sudo shutdown -h +{minutes} >/dev/null 2>&1 || true",
            check=False, capture=True, timeout_s=30)
    except subprocess.TimeoutExpired:
        pass
    print(f"[whetstone.gpu.vm] {vm.name} will be deleted by {time.strftime('%H:%M', time.localtime(deadline))} "
          f"({minutes} min) unless re-armed or stopped first", file=sys.stderr)


def _spawn_watchdog(argv: list[str], log, vm: VM) -> int:
    """Start `vm`'s watchdog detached, in its own session; returns its pid."""
    env = {**os.environ, "LAB_VM": vm.name, "LAB_VM_TYPE": vm.provider.type}
    proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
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
    vm = VM()      # before the wait: the provider's code is loaded now, not read from disk at the deadline
    time.sleep(max(0.0, deadline - time.time()))
    record = vm.provider.get(vm.name)
    if record is not None and record.state == "running":
        print(f"[whetstone.gpu.vm watchdog] deadline reached: deleting {vm.name}", file=sys.stderr)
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


def fetch(vm: VM, record: Record, remote: str, local: Path, base: str | None = None, *extra: str) -> None:
    """`remote` is relative to `base` on the VM (default the engine dir)."""
    local.mkdir(parents=True, exist_ok=True)
    _rsync(vm, *extra, f"{ssh_target(vm, record)}:{base or vm.remote_dir}/{remote}/", f"{local}/")


def _lost(vm: VM) -> bool:
    """Whether the VM stopped under a dropped ssh session; False when still running or the provider cannot say."""
    deadline = time.monotonic() + LOST_WAIT_S
    while True:
        try:
            record = vm.provider.get(vm.name)
        except ProviderError as e:
            print(f"[whetstone.gpu.vm] state after the dropped session unknown: {e}", file=sys.stderr)
            return False
        if record is None or record.state in ("stopped", "stopping"):
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(POLL_S)


if __name__ == "__main__":                    # the watchdog `arm` starts: `watchdog --deadline EPOCH`
    raise SystemExit(watchdog(float(sys.argv[sys.argv.index("--deadline") + 1])))
