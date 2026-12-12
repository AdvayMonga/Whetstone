"""The queue's runner over a directory store, with real processes: a job's output and end, each way it is killed."""
import io
import tarfile
import time

import pytest

from lab.queue import jobs as J
from lab.queue import runner as R
from lab.records.remote import DirRemote
from tests.test_lab_queue import sub, tree


def go(tmp_path, remote, **kw):
    return R.loop(remote, "vm1", tmp_path / "work", idle_s=0, drain=tmp_path / "drain", poll_s=0.1,
                  **{"busy": lambda: True, **kw})


def state(remote, id):
    return next(s for s in J.Queue(remote).statuses() if s.job.id == id).state


def out(remote, id):
    key = next(s for s in J.Queue(remote).statuses() if s.job.id == id).end["out"]
    t = tarfile.open(fileobj=io.BytesIO(J.get_bytes(remote, key)), mode="r:gz")
    return {m.name.removeprefix("./"): t.extractfile(m).read().decode() for m in t.getmembers() if m.isfile()}


def test_jobs_run_in_their_tree_in_order_and_report_how_they_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "TERM_WAIT_S", 1.0)
    remote, t = DirRemote(tmp_path / "store"), tree(tmp_path)
    ok = sub(remote, t, command='cat a.py; echo "$LAB_TARGET $LAB_JOB" > "$LAB_JOB_OUT/r.txt"', env={"LAB_TARGET": "t.toml"})
    bad = sub(remote, t, command="echo broke; exit 3")
    dep = sub(remote, t, after=(bad.id,))
    urgent = sub(remote, t, urgent=True)
    assert go(tmp_path, remote) == 2                        # dep waits on a failed job; urgent has its own VM
    st = {s.job.id: s for s in J.Queue(remote).statuses()}
    assert (st[ok.id].state, st[ok.id].vm, st[ok.id].attempts) == ("done", "vm1", 1)
    assert out(remote, ok.id) == {"log.txt": "x = 1\n", "r.txt": f"t.toml {ok.id}\n"}
    assert (st[bad.id].state, st[bad.id].end["reason"], st[bad.id].end["log_tail"]) == ("failed", "exit 3", "broke\n")
    assert st[dep.id].state == st[urgent.id].state == "waiting" and not list((tmp_path / "work").iterdir())
    assert go(tmp_path, remote, only=urgent.id) == 1 and state(remote, urgent.id) == "done"


def test_a_job_is_killed_at_its_time_limit_when_it_stalls_and_when_cancelled(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "TERM_WAIT_S", 1.0)
    remote, t = DirRemote(tmp_path / "store"), tree(tmp_path)
    slow = J.submit(remote, "echo start; sleep 60 & wait", t, None, "s", 1, 30)
    still = J.submit(remote, "sleep 60", t, None, "s", 60, 1)
    busy = J.submit(remote, "sleep 2; echo woke", t, None, "s", 60, 1)
    t0 = time.monotonic()
    assert go(tmp_path, remote, busy=lambda: False) == 3
    st = {s.job.id: s for s in J.Queue(remote).statuses()}
    assert (st[slow.id].state, st[slow.id].end["reason"]) == ("killed", "time limit (1 s)")
    assert st[slow.id].end["log_tail"] == "start\n" and out(remote, slow.id) == {"log.txt": "start\n"}
    assert (st[still.id].state, st[still.id].end["reason"][:7]) == ("killed", "stalled")
    assert st[busy.id].end["reason"][:7] == "stalled" and time.monotonic() - t0 < 20
    working = J.submit(remote, "sleep 2; echo woke", t, None, "s", 60, 1)       # a quiet log, a busy GPU: not stalled
    stopped = J.submit(remote, "sleep 60", t, None, "s", 60, 30)
    J.cancel(remote, stopped.id)
    J.put_json(remote, f"{J.JOBS}/{stopped.id}/claim-1.json", {"vm": "vm1"})    # cancelled once it was running
    assert go(tmp_path, remote) == 1 and state(remote, working.id) == "done"
    s = next(x for x in J.Queue(remote).statuses() if x.job.id == stopped.id)
    end = R.run(remote, s.job, 1, tmp_path / "w2", "vm1", busy=lambda: True, poll_s=0.1)
    assert (end["state"], end["reason"], end["out"]) == ("cancelled", "cancelled", f"{J.JOBS}/{stopped.id}/out-1.tgz")


def test_the_runner_stops_for_a_drain_file_and_a_broken_job_ends_failed(tmp_path):
    remote, t = DirRemote(tmp_path / "store"), tree(tmp_path)
    job = sub(remote, t)
    (tmp_path / "drain").write_text("")
    assert go(tmp_path, remote) == 0 and J.Queue(remote).statuses()[0].state == "waiting"
    (tmp_path / "drain").unlink()
    (remote.root / J.TREES / f"{job.tree}.tgz").unlink()                        # its tree is gone
    assert go(tmp_path, remote) == 1
    s = J.Queue(remote).statuses()[0]
    assert s.state == "failed" and s.end["reason"].startswith("runner: ")


def test_a_killed_jobs_children_die_and_a_failed_upload_does_not_change_the_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "TERM_WAIT_S", 1.0)
    remote, t = DirRemote(tmp_path / "store"), tree(tmp_path)
    pid = tmp_path / "pid"
    # the shell exits on TERM at once; its child ignores TERM and must still be gone before the next job
    J.submit(remote, f"sh -c 'trap \"\" TERM; echo $$ > {pid}; sleep 60' & sleep 60", t, None, "s", 1, 30)
    assert go(tmp_path, remote) == 1
    import os
    import pytest
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)
    ok = sub(remote, t, command="echo fine")

    def broken(key, path):
        if "/out-" in key:
            raise OSError("store down")
        return DirRemote.put(remote, key, path)
    monkeypatch.setattr(remote, "put", broken)
    assert go(tmp_path, remote) == 1
    end = next(s for s in J.Queue(remote).statuses() if s.job.id == ok.id).end
    assert (end["state"], end["log_tail"], end["upload_error"]) == ("done", "fine\n", "OSError: store down")
    monkeypatch.undo()
    quiet = J.submit(remote, "sleep 1", t, None, "s", 60, 30)      # the cancel check fails: the job still runs to its end
    monkeypatch.setattr(remote, "exists", lambda key: (_ for _ in ()).throw(OSError("store down")))
    assert go(tmp_path, remote) == 1 and state(remote, quiet.id) == "done"



def test_the_runner_powers_the_vm_off_when_it_exits_even_after_a_crash(monkeypatch):
    offs = []
    monkeypatch.setattr(R, "power_off", lambda: offs.append(1))
    monkeypatch.setattr(R, "open_remote", lambda: None)
    monkeypatch.setattr(R, "loop", lambda *a, **k: 0)
    assert R.main(["--vm", "v"]) == 0 and offs == [1]

    def boom(*a, **k):
        raise RuntimeError("store down")
    monkeypatch.setattr(R, "loop", boom)
    with pytest.raises(RuntimeError):
        R.main(["--vm", "v"])
    assert offs == [1, 1]
