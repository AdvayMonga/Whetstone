"""lab run: nothing started while something is missing or a VM exists, an ended run's VM deleted first, the job's
command and the billing line."""
from __future__ import annotations

import types

import pytest

from lab import launch_loop_run
from lab.infra.cloud import vm as lab_vm
from whetstone.gpu import vm as gpu_vm
from lab.kernels.run import launch_kernel_search
from lab.loop import record
from lab.loop import run_prerequisites as S
from whetstone.records.remote import DirRemote


class FakeProvider:
    default_user = "lab"

    def __init__(self, state=None):
        self.state = state

    def get(self, name):
        return None if self.state is None else gpu_vm.Record(name, self.state, "203.0.113.9", "t")

    def account(self):
        return "sa-1"


@pytest.fixture
def host(tmp_path, monkeypatch):
    h = types.SimpleNamespace(provider=FakeProvider(), remote=DirRemote(tmp_path / "store"), went=[], deleted=[],
                              problems=(), unready=())
    real = lab_vm.VM
    monkeypatch.setattr(lab_vm, "VM", lambda: real(name="lab-gpu", provider=h.provider))
    monkeypatch.setattr(gpu_vm, "left_s", lambda v: 3600.0)
    monkeypatch.setattr(S, "setup", lambda v: h.problems)
    monkeypatch.setattr(S, "engine_ref", lambda repo: ({"commit": "abc", "onto": "main",
                                                        "origin": "https://github.com/o/r.git"}, h.unready))
    monkeypatch.setattr("whetstone.records.remote.open_remote", lambda: h.remote)

    def go(v, run_id, job):
        h.went.append((run_id, job))
        h.provider.state = "running"

    def stop(v, keep_disk=False):
        h.deleted.append(v.name)
        h.provider.state = None
    monkeypatch.setattr(launch_kernel_search, "go", go)
    monkeypatch.setattr(gpu_vm, "stop", stop)
    return h


def test_no_flags_start_one_turn_of_the_default_task(host, capsys):
    assert launch_loop_run.main([]) == 0
    (run_id, job), = host.went
    assert run_id.startswith("run-") and job == ["lab.loop.loop_run_on_vm", "--task", "lab/tasks/single_stream.toml", "--commit",
                                                  "abc", "--onto", "main", "--origin", "https://github.com/o/r.git"]
    out = capsys.readouterr().out
    assert f"{run_id}: running on lab-gpu" in out
    assert out.strip().splitlines()[-1] == "billing: VM lab-gpu is running; deleted by its deadline in 1.0 h"


def test_the_turns_and_the_budget_go_to_the_job(host):
    assert launch_loop_run.main(["--n", "loop", "--budget", "40"]) == 0 and launch_loop_run.main(["--n", "3"]) == 2    # the VM now exists
    assert host.went[0][1][3:7] == ["--n", "loop", "--budget", "40"] and len(host.went) == 1


def test_nothing_is_started_on_bad_flags_a_problem_or_an_existing_vm(host, capsys):
    assert launch_loop_run.main(["--n", "loop"]) == 2 and "--n loop needs --budget" in capsys.readouterr().err
    assert launch_loop_run.main(["--task", "/etc/hosts"]) == 2
    host.problems = (S.Problem("no model key", "set ANTHROPIC_API_KEY in .env"),)
    assert launch_loop_run.main([]) == 2
    assert "- no model key\n  fix: set ANTHROPIC_API_KEY in .env" in capsys.readouterr().err
    host.problems, host.unready = (), (S.Problem("the engine's main is not pushed", "git push the engine's main"),)
    assert launch_loop_run.main([]) == 2 and "main is not pushed" in capsys.readouterr().err
    host.unready, host.provider.state = (), "running"
    assert launch_loop_run.main([]) == 2
    io = capsys.readouterr()
    assert "lab-gpu already exists" in io.err and io.out.startswith("billing: VM lab-gpu is running")
    assert host.went == [] and host.deleted == []


def test_the_vm_of_an_ended_run_is_deleted_before_the_next_starts(host, capsys):
    record.record(host.remote, "run-0", {"state": "done", "vm": "lab-gpu"}, host.remote.root / "none")
    host.provider.state = "stopped"
    assert launch_loop_run.main([]) == 0
    assert host.deleted == ["lab-gpu"] and len(host.went) == 1 and "the VM of run-0" in capsys.readouterr().out


def test_the_default_task_is_found_from_any_folder(host, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert launch_loop_run.main([]) == 0 and host.went[0][1][2] == "lab/tasks/single_stream.toml"


def test_engine_ref_names_what_is_uncommitted_or_unpushed(tmp_path):
    import subprocess
    g = lambda *a, cwd: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True,
                                       capture_output=True, text=True).stdout.strip()
    origin, repo = tmp_path / "origin.git", tmp_path / "repo"
    g("init", "-q", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    g("clone", "-q", str(origin), str(repo), cwd=tmp_path)
    (repo / "a.py").write_text("x = 1\n")
    g("add", "a.py", cwd=repo)
    g("commit", "-qm", "one", cwd=repo)
    ref, problems = S.engine_ref(repo)
    assert ref["onto"] == "main" and ref["origin"] == str(origin)
    assert [p.what for p in problems] == ["the engine's main is not pushed"]
    g("push", "-q", "origin", "main", cwd=repo)
    (repo / "a.py").write_text("x = 2\n")
    ref, problems = S.engine_ref(repo)
    assert ref["commit"] is None and problems[0].what.endswith("has uncommitted changes")
    g("checkout", "-q", ".", cwd=repo)
    ref, problems = S.engine_ref(repo)
    assert problems == () and ref["commit"] == g("rev-parse", "HEAD", cwd=repo)
