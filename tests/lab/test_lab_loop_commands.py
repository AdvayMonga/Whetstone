"""setup, lab status and the job on the VM, with fakes of the provider, the store and the loop."""
from __future__ import annotations

import io
import json

from lab.infra.cloud import vm as lab_vm
from whetstone.gpu import vm as gpu_vm
from whetstone.gpu.providers import ProviderError
from lab.loop import loop_run_on_vm, run_turns, record, loop_run_status
from lab.loop.run_prerequisites import setup
from whetstone.records.remote import DirRemote

ENV = {"LAB_TARGET": "evals/targets/inference-server.toml", "ANTHROPIC_API_KEY": "sk", "GH_TOKEN": "gh"}


class FakeProvider:
    default_user = "lab"

    def __init__(self, state=None, login=True, account=True):
        self.state, self.login, self.ok, self.stopped, self.asked = state, login, account, [], []

    def get(self, name):
        if not self.login:
            raise ProviderError("not logged in")
        return None if self.state is None else gpu_vm.Record(name, self.state, "203.0.113.9", "t")

    def account(self):
        self.asked.append("account")
        if not self.ok:
            raise ProviderError("permission denied")
        return "sa-1"

    def stop_id(self, instance):
        self.stopped.append(instance)


def _vm(p):
    return lab_vm.VM(name="lab-gpu", provider=p)


def test_setup_finds_nothing_on_a_ready_machine_and_names_each_missing_thing_with_its_fix(tmp_path):
    env = {**ENV, "LAB_STORE": str(tmp_path / "store")}
    p = FakeProvider()
    assert setup(_vm(p), env) == () and p.asked == ["account"]
    found = setup(_vm(FakeProvider(account=False)), {"LAB_TARGET": "/etc/target.toml", "LAB_STORE": str(tmp_path)})
    assert [x.what.split(":")[0] for x in found] == [
        "LAB_TARGET names no target spec inside this repo", "no model key", "no GitHub token",
        "no service account for the VM to stop itself as"]
    assert all(x.fix for x in found)


def test_setup_does_not_ask_for_the_account_when_the_login_fails(tmp_path, monkeypatch):
    monkeypatch.delenv("LAB_STORE", raising=False)
    p = FakeProvider(login=False)
    found = setup(_vm(p), ENV)
    assert [x.what.split(":")[0] for x in found] == ["no store", "the cloud cannot be asked"] and p.asked == []


def _status(tmp_path, monkeypatch, state, vm_state):
    remote, p, deleted = DirRemote(tmp_path / "store"), FakeProvider(vm_state), []
    record.record(remote, "run-1", {"state": state, "stage": "turn", "turn": 2, "wins": 1, "spent_usd": 12.5,
                                    "vm": "lab-gpu"}, tmp_path / "ledger")
    monkeypatch.setattr(gpu_vm, "stop", lambda v, keep_disk=False: deleted.append(v.name) or setattr(p, "state", None))
    monkeypatch.setattr(gpu_vm, "left_s", lambda v: 0.0)
    return remote, _vm(p), deleted


def test_status_reads_the_newest_run_and_leaves_a_running_vm(tmp_path, monkeypatch):
    remote, v, deleted = _status(tmp_path, monkeypatch, "running", "running")
    lines = loop_run_status.status(remote, v)
    assert lines[0].startswith("run-1: running, turn, turn 2, 1 win(s), $12.50") and deleted == []
    assert loop_run_status.billing(v) == "billing: VM lab-gpu is running; `lab vm stop` deletes it"
    assert loop_run_status.status(remote, v, "run-9") == ["run-9 is not in the store"]


def test_status_deletes_the_vm_of_a_run_that_ended_or_lost_it_and_prints_the_report(tmp_path, monkeypatch):
    remote, v, deleted = _status(tmp_path, monkeypatch, "done", "stopped")
    record._put(remote, f"{record.PREFIX}/run-1/report.md", "# run-1\n\nturn 1: win\n")
    lines = loop_run_status.status(remote, v)
    assert "turn 1: win" in lines[1] and lines[-1] == "  lab-gpu deleted" and deleted == ["lab-gpu"]
    assert loop_run_status.billing(v) == "billing: nothing"
    remote, v, deleted = _status(tmp_path / "b", monkeypatch, "running", "stopped")
    lines = loop_run_status.status(remote, v)
    assert "its VM is stopped: the run ended without finishing" in lines[1] and deleted == ["lab-gpu"]
    remote, v, deleted = _status(tmp_path / "c", monkeypatch, "failed", None)
    assert len(loop_run_status.status(remote, v)) == 1 and deleted == []


def test_status_leaves_a_vm_the_run_was_not_on(tmp_path, monkeypatch):
    remote, v, deleted = _status(tmp_path, monkeypatch, "done", "running")
    other = lab_vm.VM(name="kgen-vm", provider=v.provider)
    assert not loop_run_status.tidy(other, record.status(remote, "run-1")) and deleted == []
    assert not loop_run_status.tidy(v, {"state": "done"}) and deleted == []        # a status without its VM


def _job(tmp_path, monkeypatch, run, prepared=None):
    remote, p, prepared = DirRemote(tmp_path / "store"), FakeProvider(), [] if prepared is None else prepared
    monkeypatch.setattr("whetstone.records.remote.open_remote", lambda: remote)
    monkeypatch.setattr("whetstone.gpu.providers.load", lambda name: p)
    monkeypatch.setattr("lab.kernels.run.kernel_search_on_vm.detach", lambda log: False)
    monkeypatch.setattr(loop_run_on_vm.engine_paths, "ENV_ROOT", tmp_path)
    monkeypatch.setattr(loop_run_on_vm.engine_paths, "repo", lambda: tmp_path)
    monkeypatch.setattr(loop_run_on_vm.engine_paths, "python", lambda: "python")
    monkeypatch.setattr(loop_run_on_vm.sync, "pull_ledger", lambda root, r: 0)
    monkeypatch.setattr(loop_run_on_vm, "prepare", lambda *a: prepared.append(a))
    monkeypatch.setattr(loop_run_on_vm, "parts", lambda provider, instance: "parts")
    monkeypatch.setattr("lab.budget.gpu_rate", lambda: (3.0, True))
    monkeypatch.setattr("evals.targets.target_spec.load", lambda: "target")
    monkeypatch.setattr("lab.goal.Goal.load", lambda path, root: f"goal {path.name}")
    monkeypatch.setattr(run_turns, "run", run)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"LAB_TARGET": "t.toml", "ANTHROPIC_API_KEY": "sk-test"})))
    monkeypatch.setenv("LAB_TARGET", "t.toml")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return remote, p, ["--run", "run-1", "--task", "lab/tasks/t.toml", "--commit", "abc", "--onto", "main",
                       "--origin", "https://github.com/o/r.git", "--vm", "lab-gpu", "--instance", "ci-1",
                       "--deadline", "4e9"]


def test_the_job_hands_the_loop_its_plan_the_task_and_the_engines_branch(tmp_path, monkeypatch):
    import os
    seen = {}

    def run(plan, task, goal, t, wk, parts, remote, work, onto):
        seen.update(plan=plan, task=task, goal=goal, onto=onto, work=work, key=os.environ.get("ANTHROPIC_API_KEY"))
    prepared = []
    remote, p, argv = _job(tmp_path, monkeypatch, run, prepared)
    assert loop_run_on_vm.main([*argv, "--n", "loop", "--budget", "40"]) == 0
    assert prepared == [(tmp_path, "https://github.com/o/r.git", "main", "abc")]
    assert seen["plan"] == run_turns.Plan("run-1", None, 40.0, 3.0, "lab-gpu") and seen["task"] == "lab/tasks/t.toml"
    assert seen["goal"] == "goal t.toml"
    assert seen["onto"] == "main" and seen["work"] == tmp_path / "local" / "runs" / "loop" / "run-1"
    assert seen["key"] == "sk-test" and p.stopped == []          # the loop's own finish stops the VM


def test_a_job_that_cannot_start_its_loop_records_the_failure_and_stops_the_vm(tmp_path, monkeypatch):
    remote, p, argv = _job(tmp_path, monkeypatch, lambda *a: None)
    assert loop_run_on_vm.main([*argv, "--n", "loop"]) == 0                 # --n loop without a budget
    st = record.status(remote, "run-1")
    assert st["state"] == "failed" and "--n loop needs --budget" in st["reason"] and p.stopped == ["ci-1"]
    assert st["vm"] == "lab-gpu"


def test_no_way_is_wired_so_no_gap_is_open(monkeypatch):
    from lab.loop.types import Gap
    monkeypatch.setattr("lab.kernels.kernel_search_llm.Claude", lambda: None)
    assert loop_run_on_vm.WAYS == {} and not loop_run_on_vm.parts(FakeProvider(), "ci-1").wired(Gap("kernels", 1, None, 1))


def test_prepare_makes_the_pushed_tree_the_commit_on_its_branch(tmp_path):
    import subprocess
    run = lambda *a, cwd=None: subprocess.run(a, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n")
    run("git", "init", "-q", "-b", "main", cwd=src)
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "one", "--allow-empty", cwd=src)
    run("git", "add", "a.py", cwd=src)
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "two", cwd=src)
    sha = run("git", "rev-parse", "HEAD", cwd=src)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.py").write_text("x = 1\n")
    (tree / ".git").mkdir()                                  # a stale one from an earlier run
    loop_run_on_vm.prepare(tree, str(src), "main", sha)
    assert run("git", "rev-parse", "HEAD", cwd=tree) == sha and run("git", "status", "--porcelain", cwd=tree) == ""
    assert run("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=tree) == "main"
    assert run("git", "remote", "get-url", "origin", cwd=tree) == str(src)


def test_git_env_sets_the_author_and_github_auth_without_argv():
    env = loop_run_on_vm.git_env("tok")
    keys = {env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env["GIT_CONFIG_COUNT"]))}
    assert keys["user.name"] == "perf" and keys["http.https://github.com/.extraheader"].startswith("AUTHORIZATION: basic ")
    assert loop_run_on_vm.git_env(None)["GIT_CONFIG_COUNT"] == "2"
