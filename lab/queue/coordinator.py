"""The queue's coordinator, on an always-on machine: starts a GPU VM when there is work, deletes it when there is
none, and ends the jobs that can no longer run.

    python -m lab.queue.coordinator --cap-usd USD [--batch N] [--max-wait MIN]

The shared VM starts once `batch` jobs wait or the oldest has waited `max-wait`; an urgent job gets its own VM at
once. A VM whose runner has exited is deleted. A job whose VM went away is run again once. When the last 24 hours'
GPU spend passes the cap nothing starts and the running VMs finish the job in hand. A VM that came up and ran no job
is not started again for RETRY_S, and after MAX_FAILS in a row not at all."""

from __future__ import annotations

import argparse
import shlex
import sys
import threading
import time
from dataclasses import dataclass

from lab.queue import jobs as J
from lab.records.remote import Remote, open_remote

TICK_S = 30.0
RETRY_S = 600.0             # after a VM came up and ran nothing, before the next try
MAX_FAILS = 3               # ... and after this many in a row it is not started again
MAX_UNREACHED = 10          # probes in a row a running VM may not answer before it is taken as gone
ADOPT_S = 2 * 86400.0       # a restarted coordinator looks for the VMs of urgent jobs this recent
USAGE = "queue/usage"       # <start>-<vm>.json: one VM's billed time, written when it is deleted
STORE_ENV = ("LAB_STORE", "LAB_STORE_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
ENV_FILE = "~/.queue-env"   # the store's settings on the VM, sent over ssh's stdin


@dataclass(frozen=True)
class Config:
    cap_usd: float                  # GPU spend over 24 hours above which nothing starts
    usd_per_hour: float
    batch: int = 3                  # waiting jobs that start the shared VM ...
    max_wait_s: float = 7200.0      # ... or the oldest has waited this long
    shared: str = "lab-queue"


def vm_name(job: J.Job, cfg: Config) -> str:
    """The VM a job runs on: its own when urgent."""
    return f"lab-q-{job.id[-6:]}" if job.urgent else cfg.shared


def decide(statuses: list[J.Status], up: dict[str, str], now: float, cfg: Config, spent: float) -> list[tuple]:
    """What to do this tick. `up`: each existing VM's state, starting | busy (its runner is alive) | idle | gone
    (stopped under us). Actions: (end, id, state, reason), (lost, id, attempt), (start, vm, only), (drain, vm),
    (delete, vm)."""
    acts: list[tuple] = [("end", s.job.id, "cancelled" if why == "cancelled" else "failed", why)
                         for s, why in J.blocked(statuses)]
    acts += [("lost", s.job.id, s.attempts) for s in statuses
             if s.state == "running" and up.get(s.vm) not in ("busy", "starting")]
    acts += [("delete", name) for name, state in up.items() if state in ("idle", "gone")]
    if spent >= cfg.cap_usd:
        return acts + [("drain", name) for name, state in up.items() if state == "busy"]
    ready = J.runnable(statuses)
    acts += [("start", vm_name(s.job, cfg), s.job.id) for s in ready if s.job.urgent and vm_name(s.job, cfg) not in up]
    queued = [s for s in ready if not s.job.urgent]
    if queued and cfg.shared not in up and (len(queued) >= cfg.batch
                                            or now - min(s.job.submitted_at for s in queued) >= cfg.max_wait_s):
        acts.append(("start", cfg.shared, None))
    return acts


class Cloud:
    """The GPU VMs, through lab.infra.cloud.vm."""

    def __init__(self):
        self.unreached: dict[str, int] = {}

    def _vm(self, name: str):
        from lab.infra.cloud import vm
        return vm, vm.VM(name=name)

    def state(self, name: str) -> str | None:
        """busy | idle | gone, None when the VM does not exist. A running VM that does not answer is busy until it
        has not answered MAX_UNREACHED times in a row, then gone."""
        import subprocess
        vm, v = self._vm(name)
        record = v.provider.get(name)
        if record is None:
            self.unreached.pop(name, None)
            return None
        if record.state != "running":
            return "gone"
        try:
            code = vm.ssh(v, record, "pgrep -f '[l]ab.queue.runner' >/dev/null", check=False, timeout_s=30).returncode
        except (subprocess.TimeoutExpired, vm.ProviderError):
            code = 255
        if code == 255:
            self.unreached[name] = self.unreached.get(name, 0) + 1
            return "gone" if self.unreached[name] >= MAX_UNREACHED else "busy"
        self.unreached.pop(name, None)
        return "busy" if code == 0 else "idle"

    def start(self, name: str, only: str | None) -> None:
        """A VM created, set up and running the queue's runner."""
        import os
        import subprocess
        vm, v = self._vm(name)
        record = vm.start(v)
        vm.wait_ssh(v, record)
        vm.arm(v, record, vm.MAX_MINUTES)
        if vm.setup(v) != 0:
            raise RuntimeError(f"{name}: setup failed")
        env = "".join(f"export {k}={shlex.quote(os.environ[k])}\n" for k in STORE_ENV if k in os.environ)
        subprocess.run(["ssh", *v.ssh_opts, vm.ssh_target(v, record), f"umask 077; cat > {ENV_FILE}"], input=env,
                       text=True, check=True, timeout=60, capture_output=True)
        venv = f"{v.remote_dir}/.venv"
        vm.ssh(v, record, f"~/.local/bin/uv pip install -q --python {venv}/bin/python boto3 && cd {v.env_dir} && "
                          f"rm -f ~/queue-drain && . {ENV_FILE} && PYTHONPATH=. setsid nohup {venv}/bin/python "
                          f"-m lab.queue.runner --vm {shlex.quote(name)} --venv {venv}"
                          f"{' --only ' + shlex.quote(only) if only else ''} > ~/queue-runner.log 2>&1 < /dev/null &",
               timeout_s=300)

    def drain(self, name: str) -> None:
        vm, v = self._vm(name)
        vm.ssh(v, v.provider.get(name), "touch ~/queue-drain", check=False, timeout_s=30)

    def delete(self, name: str) -> None:
        vm, v = self._vm(name)
        vm.stop(v)


class Coordinator:
    def __init__(self, remote: Remote, cloud, cfg: Config, clock=time.time):
        self.remote, self.cloud, self.cfg, self.clock = remote, cloud, cfg, clock
        self.q = J.Queue(remote)
        self.since: dict[str, float] = {}           # each VM this coordinator has up, and from when
        self.starting: dict[str, threading.Thread] = {}
        self.retry_at: dict[str, float] = {}
        self.fails: dict[str, int] = {}             # starts in a row after which the VM ran no job
        self.adopted = False

    def spent(self) -> float:
        """GPU dollars over the last 24 hours: the closed VMs' usage and the running ones' time so far."""
        now, rate = self.clock(), self.cfg.usd_per_hour / 3600
        day = [self.q._json(k) for k in self.remote.keys(USAGE + "/")]
        return (sum(u["usd"] for u in day if u["end"] > now - 86400)
                + sum((now - t) * rate for t in self.since.values()))

    def _start(self, name: str, only: str | None) -> None:
        try:
            self.cloud.start(name, only)
        except Exception as e:                      # noqa: BLE001  the VM is deleted as idle; _close counts the failure
            print(f"[queue] {name} failed to start: {type(e).__name__}"
                  + ("" if hasattr(e, "cmd") else f": {e}"), file=sys.stderr, flush=True)

    def _close(self, name: str, statuses: list[J.Status]) -> None:
        """VM `name` is gone: its billed time written, and whether it ran any job counted."""
        start, end = self.since[name], self.clock()
        J.put_json(self.remote, f"{USAGE}/{start:.0f}-{name}.json",
                   {"vm": name, "start": start, "end": end, "usd": (end - start) / 3600 * self.cfg.usd_per_hour})
        del self.since[name]
        if any(s.vm == name and (s.state == "running" or s.end and s.end["at"] >= start) for s in statuses):
            self.fails.pop(name, None)
        else:
            self.fails[name] = self.fails.get(name, 0) + 1
            self.retry_at[name] = end + RETRY_S
            print(f"[queue] {name} ran no job ({self.fails[name]} in a row)"
                  + ("; it will not be started again" if self.fails[name] >= MAX_FAILS else ""), file=sys.stderr, flush=True)

    def tick(self) -> list[tuple]:
        """One round: read the queue and the VMs, act. Returns the actions taken."""
        statuses, now = self.q.statuses(), self.clock()
        if not self.adopted:                        # VMs a coordinator before this one left up
            recent = [s for s in statuses if s.job.urgent and s.job.submitted_at > now - ADOPT_S]
            for name in {self.cfg.shared} | {vm_name(s.job, self.cfg) for s in recent}:
                if self.cloud.state(name) is not None:
                    self.since.setdefault(name, now)
            self.adopted = True
        up = {}
        for name in list(self.since):
            t = self.starting.get(name)
            state = "starting" if t is not None and t.is_alive() else self.cloud.state(name)
            if state is None:                       # deleted from outside
                self._close(name, statuses)
            else:
                up[name] = state
        done = []
        for act in decide(statuses, up, now, self.cfg, self.spent()):
            kind, name = act[0], act[1]
            if kind == "end":
                J.end(self.remote, name, act[2], act[3])
            elif kind == "lost":
                J.put_json(self.remote, f"{J.JOBS}/{name}/lost-{act[2]}.json", {"at": now})
            elif kind == "start":
                if self.retry_at.get(name, 0) > now or self.fails.get(name, 0) >= MAX_FAILS:
                    continue
                self.since[name] = now
                self.starting[name] = threading.Thread(target=self._start, args=(name, act[2]), daemon=True)
                self.starting[name].start()
            elif kind == "drain":
                self.cloud.drain(name)
            elif kind == "delete":
                self.cloud.delete(name)
                self._close(name, statuses)
            done.append(act)
            print(f"[queue] {' '.join(str(a) for a in act)}", file=sys.stderr, flush=True)
        return done


def summary(remote: Remote, hours: float, now: float | None = None) -> str:
    """The jobs that ended and the GPU dollars spent in the last `hours`."""
    now = time.time() if now is None else now
    q = J.Queue(remote)
    ended = [s for s in q.statuses() if s.end and s.end["at"] > now - hours * 3600]
    usage = [u for u in (q._json(k) for k in remote.keys(USAGE + "/")) if u["end"] > now - hours * 3600]
    rows = [f"{s.job.id}  {s.state:<9} {s.end.get('seconds', 0):>6.0f}s  {s.job.owner:<24} {s.job.command[:50]}"
            + (f"  [{s.end['reason']}]" if s.end.get("reason") else "") for s in ended]
    counts = ", ".join(f"{sum(s.state == k for s in ended)} {k}" for k in J.ENDED if any(s.state == k for s in ended))
    return "\n".join([f"last {hours:g} h: {counts or 'no jobs ended'}; "
                      f"${sum(u['usd'] for u in usage):.2f} of GPU over {sum(u['end'] - u['start'] for u in usage) / 3600:.1f} VM-hours",
                      *rows])


def main(argv: list[str] | None = None) -> int:
    from lab.budget import gpu_rate
    ap = argparse.ArgumentParser(prog="python -m lab.queue.coordinator", description=__doc__.split("\n")[0])
    ap.add_argument("--cap-usd", type=float, required=True, help="GPU spend over 24 hours above which nothing starts")
    ap.add_argument("--batch", type=int, default=Config.batch, help="waiting jobs that start the shared VM")
    ap.add_argument("--max-wait", type=float, default=Config.max_wait_s / 60, help="... or minutes the oldest has waited")
    a = ap.parse_args(argv)
    rate, known = gpu_rate()
    if not known:
        ap.error("no GPU price: set LAB_GPU_USD_PER_HOUR, the cap cannot be kept without it")
    import os
    if not os.environ.get("LAB_STORE", "").startswith("s3://"):
        ap.error("LAB_STORE must be an s3:// bucket: a GPU VM cannot read a directory on this machine")
    c = Coordinator(open_remote(), Cloud(), Config(a.cap_usd, rate, a.batch, a.max_wait * 60))
    while True:
        try:
            c.tick()
        except Exception as e:                      # noqa: BLE001  one bad round (the store, the provider) is not the end
            print(f"[queue] tick failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        time.sleep(TICK_S)


if __name__ == "__main__":
    sys.exit(main())
