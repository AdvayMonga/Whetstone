"""The experiment queue: submit a job, see its state, wait for it, fetch its output, cancel it; the night's summary."""

from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import sys
import tarfile
import time
from pathlib import Path

from lab.queue import jobs as J
from lab.records.remote import open_remote

POLL_S = 30.0


def line(s: J.Status) -> str:
    took = f" {s.end['seconds']:.0f}s" if s.end and s.end.get("seconds") is not None else ""
    why = f"  {s.end['reason']}" if s.end and s.end.get("reason") else ""
    return (f"{s.job.id}  {s.state:<9}{took:>8}  {s.job.owner:<24} {'urgent ' if s.job.urgent else ''}"
            f"{s.job.command[:60]}{why}")


def wait(q: J.Queue, ids: list[str], sleep=time.sleep) -> list[J.Status]:
    """Block until every job in `ids` has ended; each one's line is printed when it does."""
    seen: set[str] = set()
    while True:
        got = {s.job.id: s for s in q.statuses() if s.job.id in ids}
        if got.keys() != set(ids):
            raise ValueError(f"no such job: {', '.join(sorted(set(ids) - got.keys()))}")
        for id in ids:
            if id in got and got[id].end and id not in seen:
                seen.add(id)
                print(line(got[id]), flush=True)
        if seen == set(ids):
            return [got[i] for i in ids]
        sleep(POLL_S)


def fetch(remote, id: str, dest: Path) -> None:
    """Ended job `id`'s output dir and log into `dest`."""
    key = json.loads(J.get_bytes(remote, f"{J.JOBS}/{id}/end.json")).get("out")
    if not key:
        raise ValueError(f"{id} left no output")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(J.get_bytes(remote, key)), mode="r:gz") as t:
        t.extractall(dest, filter="data")


def main(argv: list[str] | None = None) -> int:
    from lab.targets import engine
    ap = argparse.ArgumentParser(prog="lab queue", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit", help="queue a command to run on a GPU VM; prints the job id")
    s.add_argument("--urgent", action="store_true", help="its own VM, started at once")
    s.add_argument("--limit", type=float, required=True, help="minutes it may run before it is killed")
    s.add_argument("--stall", type=float, default=15, help="minutes of no log output and an idle GPU before it is killed")
    s.add_argument("--after", action="append", default=[], help="a job that must end done first (repeatable)")
    s.add_argument("--no-engine", action="store_true", help="the job needs no engine tree")
    s.add_argument("--owner", default=os.environ.get("LAB_OWNER") or Path.cwd().name)
    s.add_argument("command", nargs=argparse.REMAINDER)
    ls = sub.add_parser("list", help="jobs still waiting or running (--all: every job)")
    ls.add_argument("--owner")
    ls.add_argument("--all", action="store_true")
    for name, text in (("wait", "block until the jobs end; exit 1 unless all are done"), ("cancel", "stop the jobs")):
        sub.add_parser(name, help=text).add_argument("ids", nargs="+")
    f = sub.add_parser("fetch", help="a job's output dir and log")
    f.add_argument("id")
    f.add_argument("dest", type=Path)
    sm = sub.add_parser("summary", help="what ended and what it cost over the last hours")
    sm.add_argument("--hours", type=float, default=12)
    a = ap.parse_args(argv)
    remote = open_remote()
    if a.cmd == "submit":
        command = shlex.join(a.command[1:] if a.command[:1] == ["--"] else a.command)
        if not command:
            ap.error("submit needs a command")
        env = {k: os.environ[k] for k in ("LAB_TARGET",) if k in os.environ}
        job = J.submit(remote, command, engine.ENV_ROOT, None if a.no_engine else engine.repo(), a.owner,
                       int(a.limit * 60), int(a.stall * 60), a.urgent, tuple(a.after), env)
        print(job.id)
    elif a.cmd == "list":
        for st in J.Queue(remote).statuses():
            if (a.all or not st.end) and a.owner in (None, st.job.owner):
                print(line(st))
    elif a.cmd == "wait":
        return 0 if all(s.state == "done" for s in wait(J.Queue(remote), a.ids)) else 1
    elif a.cmd == "cancel":
        for id in a.ids:
            J.cancel(remote, id)
    elif a.cmd == "fetch":
        fetch(remote, a.id, a.dest)
    elif a.cmd == "summary":
        from lab.queue.coordinator import summary
        print(summary(remote, a.hours))
    return 0


if __name__ == "__main__":
    sys.exit(main())
