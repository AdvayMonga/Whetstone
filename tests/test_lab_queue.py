"""The experiment queue over a directory store: submit, the states a job's keys spell, what may run, the CLI."""
import subprocess

import pytest

from lab.queue import __main__ as cli
from lab.queue import jobs as J
from lab.records.remote import DirRemote


def tree(tmp_path, name="env", **files):
    d = tmp_path / name
    d.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    for f, text in {"a.py": "x = 1\n", ".gitignore": "ignored/\n", **files}.items():
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text(text)
    (d / "ignored").mkdir()
    (d / "ignored" / "big.bin").write_text("no")
    return d


def sub(remote, t, **kw):
    return J.submit(remote, kw.pop("command", "echo hi"), t, None, kw.pop("owner", "s1"), 60, 30, **kw)


def test_a_tree_ships_what_git_would_and_is_stored_once(tmp_path):
    remote, t = DirRemote(tmp_path / "store"), tree(tmp_path, **{"sub/b.txt": "b"})
    sha = J.put_tree(remote, t)
    assert J.put_tree(remote, t) == sha and len(remote.keys(J.TREES)) == 1
    J.get_tree(remote, sha, tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").rglob("*") if p.is_file()) == [".gitignore", "a.py", "b.txt"]
    (t / "a.py").chmod(0o755)
    exe = J.put_tree(remote, t)
    J.get_tree(remote, exe, tmp_path / "out2")
    assert exe != sha and (tmp_path / "out2" / "a.py").stat().st_mode & 0o777 == 0o755
    (t / "a.py").write_text("x = 2\n")
    assert J.put_tree(remote, t) not in (sha, exe)


def test_a_jobs_state_is_the_keys_it_has(tmp_path):
    remote, t = DirRemote(tmp_path / "store"), tree(tmp_path)
    q, job = J.Queue(remote), sub(remote, t)
    assert [(s.state, s.attempts, s.vm) for s in q.statuses()] == [("waiting", 0, None)]
    assert J.put_json(remote, f"{J.JOBS}/{job.id}/claim-1.json", {"vm": "v1"})
    assert not J.put_json(remote, f"{J.JOBS}/{job.id}/claim-1.json", {"vm": "v2"})       # one claim wins
    assert [(s.state, s.attempts, s.vm) for s in q.statuses()] == [("running", 1, "v1")]
    J.put_json(remote, f"{J.JOBS}/{job.id}/lost-1.json", {})
    assert q.statuses()[0].state == "waiting" and J.runnable(q.statuses())[0].job == job
    J.put_json(remote, f"{J.JOBS}/{job.id}/claim-2.json", {"vm": "v3"})
    assert J.end(remote, job.id, "done", seconds=3.0) and not J.end(remote, job.id, "failed")
    s = q.statuses()[0]
    assert (s.state, s.attempts, s.vm, s.end["seconds"]) == ("done", 2, "v3", 3.0)
    with pytest.raises(ValueError):
        J.submit(remote, "x", t, None, "s", 0, 30)


def test_what_may_run_and_what_never_can(tmp_path):
    remote, t = DirRemote(tmp_path / "store"), tree(tmp_path)
    q = J.Queue(remote)
    a = sub(remote, t)
    b = sub(remote, t, after=(a.id,))
    c = sub(remote, t, urgent=True)
    d = sub(remote, t)
    with pytest.raises(ValueError, match="no such job"):
        sub(remote, t, after=("nope",))
    assert [s.job.id for s in J.runnable(q.statuses())] == [c.id, a.id, d.id]       # urgent first, b waits for a
    J.cancel(remote, d.id)
    J.put_json(remote, f"{J.JOBS}/{a.id}/claim-1.json", {"vm": "v"})
    J.end(remote, a.id, "failed", "exit 1")
    assert [s.job.id for s in J.runnable(q.statuses())] == [c.id]
    assert {s.job.id: why for s, why in J.blocked(q.statuses())} == {b.id: f"failed: {a.id} did not finish",
                                                                    d.id: "cancelled"}
    for n in (1, 2):
        J.put_json(remote, f"{J.JOBS}/{c.id}/claim-{n}.json", {"vm": "v"})
        J.put_json(remote, f"{J.JOBS}/{c.id}/lost-{n}.json", {})
    assert dict((s.job.id, why) for s, why in J.blocked(q.statuses()))[c.id] == "failed: its VM went away 2 times"


def test_the_command_line_submits_lists_waits_and_cancels(tmp_path, monkeypatch, capsys):
    from lab.targets import engine
    t = tree(tmp_path)
    monkeypatch.setenv("LAB_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("LAB_TARGET", "evals/targets/x.toml")
    monkeypatch.setattr(engine, "ENV_ROOT", t)
    assert cli.main(["submit", "--limit", "5", "--no-engine", "--owner", "me", "--", "lab", "bench", "--x", "a b"]) == 0
    id = capsys.readouterr().out.strip()
    remote = DirRemote(tmp_path / "store")
    st = J.Queue(remote).statuses()[0]
    assert (st.job.id, st.job.command, st.job.limit_s, st.job.stall_s, st.job.owner, st.job.env) == (
        id, "lab bench --x 'a b'", 300, 900, "me", {"LAB_TARGET": "evals/targets/x.toml"})
    assert cli.main(["list", "--owner", "other"]) == 0 and capsys.readouterr().out == ""
    assert cli.main(["list"]) == 0 and id in capsys.readouterr().out

    def finish(_s):                                 # the job ends while `wait` sleeps
        J.end(remote, id, "killed", "stalled", seconds=12.0)
    assert cli.wait(J.Queue(remote), [id], sleep=finish)[0].state == "killed"
    assert "killed" in capsys.readouterr().out and cli.main(["wait", id]) == 1
    with pytest.raises(ValueError, match="no such job: nope"):
        cli.wait(J.Queue(remote), [id, "nope"])
    capsys.readouterr()
    assert cli.main(["list"]) == 0 and id not in capsys.readouterr().out      # ended jobs need --all
    assert cli.main(["cancel", id]) == 0 and J.Queue(remote).statuses()[0].cancel
