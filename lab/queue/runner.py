"""The queue's runner, on a GPU VM: claims one job at a time and runs it under its limits until none is left.

    python -m lab.queue.runner --vm NAME [--only ID] [--venv DIR] [--idle MIN]

A job runs in its own copy of its trees with LAB_JOB_OUT naming its output dir; what it prints is out/log.txt. It is
killed when it passes its time limit, when its log and the GPU have both been still for its stall limit, or when it
is cancelled. Its output dir goes to the store as out-<attempt>.tgz, then its end.json; its ledger is pushed. When the
runner exits, for any reason, it powers the VM off."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from lab.queue import jobs as J
from lab.records.remote import Remote, open_remote

POLL_S = 10.0
TERM_WAIT_S = 30.0          # between SIGTERM and SIGKILL
LOG_TAIL = 4000             # characters of the log kept in end.json
DRAIN = Path.home() / "queue-drain"     # the coordinator touches it: finish the job in hand, take no more


def gpu_busy() -> bool:
    """Whether the first GPU is computing; False where that cannot be read, so the log alone decides a stall."""
    from lab.profile import gpu
    try:
        return float((gpu.query() or {}).get("utilization.gpu") or 0) > 0
    except ValueError:
        return False


def claim(remote: Remote, q: J.Queue, vm: str, only: str | None) -> J.Status | None:
    """The first job that may run, claimed for `vm`: `only` that job, else the non-urgent ones."""
    for s in J.runnable(q.statuses()):
        if (s.job.id == only if only else not s.job.urgent) and s.attempts < J.MAX_ATTEMPTS and J.put_json(
                remote, f"{J.JOBS}/{s.job.id}/claim-{s.attempts + 1}.json", {"vm": vm, "at": time.time()}):
            return s
    return None


def _kill(proc: subprocess.Popen) -> None:
    """The job's whole process group, whether or not its first process has exited: TERM, then KILL."""
    for sig, wait in ((signal.SIGTERM, TERM_WAIT_S), (signal.SIGKILL, 5.0)):
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            proc.poll()                             # reap the first process, or its group never reads as gone
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            sig = 0                                 # then only ask whether anything is left
            time.sleep(0.1)


def watch(proc: subprocess.Popen, log: Path, job: J.Job, cancelled, busy=gpu_busy, poll_s: float = POLL_S) -> tuple[str, str]:
    """(state, reason) once the job's process ended or was killed for its limits."""
    t0 = active = time.monotonic()
    size = 0
    while True:
        try:
            code = proc.wait(poll_s)
            return ("done", "") if code == 0 else ("failed", f"exit {code}")
        except subprocess.TimeoutExpired:
            pass
        now, new = time.monotonic(), log.stat().st_size
        if new != size or busy():
            size, active = new, now
        try:
            stop = cancelled()
        except Exception:                           # noqa: BLE001  a store error is not a cancel
            stop = False
        why = ("cancelled" if stop else f"time limit ({job.limit_s} s)" if now - t0 > job.limit_s else
               f"stalled: no output and an idle GPU for {job.stall_s} s" if now - active > job.stall_s else None)
        if why:
            _kill(proc)
            return ("cancelled" if why == "cancelled" else "killed"), why


def run(remote: Remote, job: J.Job, attempt: int, work: Path, vm: str, venv: Path | None = None, busy=gpu_busy,
        poll_s: float = POLL_S) -> dict:
    """Job `job` run in `work`; its output and end.json written. Returns the end."""
    t0 = time.monotonic()
    env_dir, out, more, proc = work / "env", work / "out", {}, None
    try:
        J.get_tree(remote, job.tree, env_dir)
        out.mkdir(parents=True)
        env = {**os.environ, **job.env, "LAB_JOB": job.id, "LAB_JOB_OUT": str(out), "PYTHONPATH": str(env_dir)}
        if job.engine:
            J.get_tree(remote, job.engine, work / "engine")
            env["LAB_ENGINE_REPO"] = str(work / "engine")
        if venv:
            env.update(PATH=f"{venv}/bin:{env_dir}/bin:{env['PATH']}", LAB_ENGINE_PYTHON=f"{venv}/bin/python")
        with open(out / "log.txt", "wb") as log:
            proc = subprocess.Popen(job.command, shell=True, cwd=env_dir, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state, reason = watch(proc, out / "log.txt", job, lambda: remote.exists(f"{J.JOBS}/{job.id}/cancel.json"),
                                  busy, poll_s)
    except Exception as e:                          # noqa: BLE001  the job ends failed, the runner goes on
        state, reason = "failed", f"runner: {type(e).__name__}: {e}"[:2000]
    finally:
        if proc is not None:
            _kill(proc)                             # whatever is left of its group: the next job gets the GPU alone
    try:                                            # the job's verdict stands whatever happens to its files
        if (out / "log.txt").exists():
            with open(out / "log.txt", "rb") as f:
                f.seek(max(0, (out / "log.txt").stat().st_size - LOG_TAIL))
                more["log_tail"] = f.read().decode(errors="replace")
            with tempfile.TemporaryDirectory() as d:
                with tarfile.open(Path(d) / "out.tgz", "w:gz") as t:
                    t.add(out, arcname=".")
                key = f"{J.JOBS}/{job.id}/out-{attempt}.tgz"
                remote.put(key, Path(d) / "out.tgz")
                more["out"] = key
        if (env_dir / "local" / "ledger").is_dir():
            from lab.records import sync
            more["ledger"] = sync.push(env_dir / "local" / "ledger", remote, runs=env_dir / "local" / "runs")
    except Exception as e:                          # noqa: BLE001
        more["upload_error"] = f"{type(e).__name__}: {e}"[:2000]
    shutil.rmtree(work, ignore_errors=True)
    end = {"seconds": time.monotonic() - t0, "vm": vm, "attempt": attempt, **more}
    J.end(remote, job.id, state, reason, **end)
    return {"state": state, "reason": reason, **end}


def loop(remote: Remote, vm: str, root: Path, only: str | None = None, venv: Path | None = None,
         idle_s: float = 300.0, drain: Path = DRAIN, sleep=time.sleep, **kw) -> int:
    """Run jobs until none has been runnable for `idle_s`, `only` has run, or `drain` exists; returns how many ran."""
    q, n, idle_since = J.Queue(remote), 0, time.monotonic()
    while not drain.exists():
        s = claim(remote, q, vm, only)
        if s is None:
            if only or time.monotonic() - idle_since >= idle_s:
                break
            sleep(POLL_S)
            continue
        end = run(remote, s.job, s.attempts + 1, root / f"{s.job.id}-{s.attempts + 1}", vm, venv, **kw)
        print(f"{s.job.id} {end['state']} {end['seconds']:.0f}s {end['reason']}", flush=True)
        n, idle_since = n + 1, time.monotonic()
    return n


def power_off() -> None:
    """Power this VM off, which ends its GPU billing."""
    subprocess.run(["sudo", "shutdown", "-h", "now"], check=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.queue.runner", description=__doc__.split("\n")[0])
    ap.add_argument("--vm", required=True, help="this VM's name, written into each claim")
    ap.add_argument("--only", help="run this one job (an urgent job's own VM)")
    ap.add_argument("--venv", type=Path, help="the engine's venv: its bin is first on a job's PATH")
    ap.add_argument("--idle", type=float, default=5, help="minutes to wait for another job before exiting")
    a = ap.parse_args(argv)
    try:
        loop(open_remote(), a.vm, Path.home() / "queue", a.only, a.venv, a.idle * 60)
    finally:
        power_off()
    return 0


if __name__ == "__main__":
    sys.exit(main())
