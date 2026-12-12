"""The queue's jobs in the shared store (lab.records.remote). Every key is written once, so a job's state is the
set of keys it has:

  queue/trees/<sha>.tgz            a tree a job runs in, by content
  queue/jobs/<id>/job.json         the job as submitted
  queue/jobs/<id>/claim-<n>.json   attempt n started (which VM, when)
  queue/jobs/<id>/lost-<n>.json    attempt n's VM went away under it
  queue/jobs/<id>/cancel.json      asked to stop
  queue/jobs/<id>/end.json         how it ended: {state: done | failed | killed | cancelled, reason, seconds, ...}
  queue/jobs/<id>/out-<n>.tgz      attempt n's output dir and log (end.json names the one it goes with)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import subprocess
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lab.records.remote import Remote

JOBS, TREES = "queue/jobs", "queue/trees"
ENDED = ("done", "failed", "killed", "cancelled")
MAX_ATTEMPTS = 2            # a job whose VM went away is run once more


@dataclass(frozen=True)
class Job:
    id: str
    owner: str                      # who submitted it: the session that reads its result
    command: str                    # run by sh in the env tree, the engine's venv on PATH
    tree: str                       # queue/trees sha of this environment
    engine: str | None              # ... and of the engine, when the job needs one
    limit_s: int                    # killed when it runs longer
    stall_s: int                    # killed when its log and the GPU are both still for this long
    urgent: bool = False            # its own VM, started at once
    after: tuple[str, ...] = ()     # runs only once these are done; failed with them otherwise
    env: dict = field(default_factory=dict)
    submitted_at: float = 0.0


@dataclass(frozen=True)
class Status:
    job: Job
    state: str                      # waiting | running | done | failed | killed | cancelled
    attempts: int                   # claims so far
    vm: str | None                  # the VM of the last claim
    cancel: bool                    # asked to stop
    end: dict | None


def put_json(remote: Remote, key: str, obj: dict) -> bool:
    """`obj` at `key`; False when the key was already there."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(obj, f)
    try:
        return remote.put(key, Path(f.name))
    finally:
        os.unlink(f.name)


def get_bytes(remote: Remote, key: str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        remote.get(key, Path(d) / "x")
        return (Path(d) / "x").read_bytes()


def files(tree: Path) -> list[str]:
    """What a tree ships: tracked files and untracked ones .gitignore does not exclude."""
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=tree, capture_output=True,
                         check=True).stdout.decode()
    return sorted(f for f in out.split("\0") if f and (Path(tree) / f).is_file())


def put_tree(remote: Remote, tree: Path) -> str:
    """`tree` in the store under the hash of its files' names, modes and bytes; returns the hash."""
    h, buf = hashlib.sha256(), io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in files(tree):
            data, info = (Path(tree) / f).read_bytes(), tarfile.TarInfo(f)      # read once: what is hashed is what ships
            info.size, info.mode = len(data), (Path(tree) / f).stat().st_mode & 0o777
            h.update(f"{f}\0{info.mode}\0{len(data)}\0".encode() + data)
            t.addfile(info, io.BytesIO(data))
    sha = h.hexdigest()
    key = f"{TREES}/{sha}.tgz"
    if not remote.exists(key):
        with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as f:
            f.write(buf.getvalue())
        try:
            remote.put(key, Path(f.name))
        finally:
            os.unlink(f.name)
    return sha


def get_tree(remote: Remote, sha: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(get_bytes(remote, f"{TREES}/{sha}.tgz")), mode="r:gz") as t:
        t.extractall(dest, filter="data")


def submit(remote: Remote, command: str, tree: Path, engine: Path | None, owner: str, limit_s: int, stall_s: int,
           urgent: bool = False, after: tuple[str, ...] = (), env: dict | None = None) -> Job:
    """The job in the store, its trees with it; `after` must name jobs that exist."""
    if limit_s < 1 or stall_s < 1:
        raise ValueError("a job needs a time limit and a stall limit of at least a second")
    missing = [a for a in after if not remote.exists(f"{JOBS}/{a}/job.json")]
    if missing:
        raise ValueError(f"no such job: {', '.join(missing)}")
    job = Job(time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3), owner, command,
              put_tree(remote, tree), put_tree(remote, engine) if engine else None, limit_s, stall_s, urgent,
              tuple(after), dict(env or {}), time.time())
    put_json(remote, f"{JOBS}/{job.id}/job.json", asdict(job))
    return job


def cancel(remote: Remote, id: str) -> None:
    """Ask for job `id` to stop: a waiting job never starts, a running one is killed."""
    if not remote.exists(f"{JOBS}/{id}/job.json"):
        raise ValueError(f"no such job: {id}")
    put_json(remote, f"{JOBS}/{id}/cancel.json", {"at": time.time()})


class Queue:
    """Every job's status, read from the store; what is written once is read once."""

    def __init__(self, remote: Remote):
        self.remote, self._seen = remote, {}

    def _json(self, key: str) -> dict:
        if key not in self._seen:
            self._seen[key] = json.loads(get_bytes(self.remote, key))
        return self._seen[key]

    def statuses(self) -> list[Status]:
        """All jobs, oldest first."""
        by: dict[str, set[str]] = {}
        for k in self.remote.keys(JOBS + "/"):
            id, _, name = k[len(JOBS) + 1:].partition("/")
            by.setdefault(id, set()).add(name)
        out = []
        for id, names in sorted(by.items()):
            if "job.json" not in names:             # the submit is not complete yet
                continue
            raw = self._json(f"{JOBS}/{id}/job.json")
            job = Job(**{**raw, "after": tuple(raw["after"])})
            claims = sum(n.startswith("claim-") for n in names)
            lost = sum(n.startswith("lost-") for n in names)
            end = self._json(f"{JOBS}/{id}/end.json") if "end.json" in names else None
            state = end["state"] if end else "running" if claims > lost else "waiting"
            vm = self._json(f"{JOBS}/{id}/claim-{claims}.json")["vm"] if claims else None
            out.append(Status(job, state, claims, vm, "cancel.json" in names, end))
        return out


def runnable(statuses: list[Status]) -> list[Status]:
    """The waiting jobs that may start now, urgent first, then oldest first."""
    done = {s.job.id for s in statuses if s.state == "done"}
    ok = [s for s in statuses if s.state == "waiting" and not s.cancel and s.attempts < MAX_ATTEMPTS
          and set(s.job.after) <= done]
    return sorted(ok, key=lambda s: (not s.job.urgent, s.job.submitted_at))


def blocked(statuses: list[Status]) -> list[tuple[Status, str]]:
    """The waiting jobs that can never start, with why: cancelled, a job they come after did not end done, or their
    VM went away MAX_ATTEMPTS times."""
    ended = {s.job.id: s.state for s in statuses if s.end}
    out = []
    for s in statuses:
        if s.state != "waiting":
            continue
        bad = [a for a in s.job.after if ended.get(a, "done") != "done"]
        if s.cancel:
            out.append((s, "cancelled"))
        elif bad:
            out.append((s, f"failed: {bad[0]} did not finish"))
        elif s.attempts >= MAX_ATTEMPTS:
            out.append((s, f"failed: its VM went away {s.attempts} times"))
    return out


def end(remote: Remote, id: str, state: str, reason: str = "", **more) -> bool:
    """Write how job `id` ended; False when it had already ended."""
    assert state in ENDED, state
    return put_json(remote, f"{JOBS}/{id}/end.json", {"state": state, "reason": reason, "at": time.time(), **more})
