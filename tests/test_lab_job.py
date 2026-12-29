"""lab.infra.cloud.job against the fake cloud of test_lab_vm: another repo's whetstone.toml job on a GPU VM."""

from __future__ import annotations

import json
import subprocess

import pytest

from lab.infra.cloud import job
from lab.infra.cloud import vm as labvm
from test_lab_vm import calls, fake  # noqa: F401  (the fixture)

CONFIG = '''
secrets = ["MY_TOKEN"]

[vm]
type = "gpu-l40s-a/1gpu-8vcpu-32gb"
max_hours = 2

[setup]
script = "tools/setup.sh big"
models = ["org/model-a"]

[jobs.bench]
run = "python bench.py --out local/bench"
fetch = "local/bench"

[jobs.smoke]
run = "true"

[jobs.jailed]
run = "python untrusted.py"
sandbox = true
'''


@pytest.fixture
def repo(fake, monkeypatch):  # noqa: F811
    root = fake / "myrepo"
    root.mkdir()
    (root / "whetstone.toml").write_text(CONFIG)
    for a in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(root), *a], check=True)
    for k in ("LAB_VM", "LAB_VM_DIR", "LAB_VM_TYPE"):
        monkeypatch.setenv(k, "")            # recorded, so what job.main sets is undone after the test
        monkeypatch.delenv(k)
    monkeypatch.setenv("MY_TOKEN", "s3cret value")
    monkeypatch.chdir(root)
    return root


def remote(fake_dir):
    """The commands run on the VM, in order, without the ssh probes."""
    return [c[-1] for c in calls(fake_dir) if c[0] == "ssh" and c[-1] != "true" and "shutdown" not in c[-1]
            and "cat > ~/.whetstone/env" not in c[-1]]


def test_a_job_is_pushed_set_up_run_fetched_and_the_vm_deleted(repo, fake):  # noqa: F811
    assert job.main(["bench"]) == 0
    log = calls(fake)
    create = next(c for c in log if c[:3] == ["compute", "instance", "create"])
    assert create[create.index("--resources-preset") + 1] == "1gpu-8vcpu-32gb"           # [vm] type
    rsyncs = [c for c in log if c[0] == "rsync"]
    assert rsyncs[0][-1] == "lab@203.0.113.9:~/myrepo/" and "--filter=:- .gitignore" in rsyncs[0]
    assert "--exclude=.env" in rsyncs[0] and rsyncs[0][-2] == f"{repo}/"
    setup, run = remote(fake)
    assert "base-setup.sh org/model-a" in setup and "cd ~/myrepo && bash -lc '. ~/.whetstone/env; tools/setup.sh big'" in setup
    assert run == "cd ~/myrepo && timeout --signal=TERM --kill-after=60 120m bash -lc '. ~/.whetstone/env; python bench.py --out local/bench'"
    out = next((repo / "local" / "runs").iterdir())
    assert rsyncs[-1][-2] == "lab@203.0.113.9:~/myrepo/local/bench/" and rsyncs[-1][-1] == f"{out}/"
    manifest = json.loads((out / "manifest.json").read_text())
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    assert manifest["job"] == "bench" and manifest["commit"] == sha and manifest["exit"] == 0
    assert manifest["dirty"] is False and manifest["vm_type"] == "gpu-l40s-a/1gpu-8vcpu-32gb" and manifest["spot"] is True
    assert out.name.endswith(f"-bench-{sha[:7]}")
    assert labvm.VM().provider.get("lab-myrepo") is None                                   # billing ended


def test_keep_leaves_the_vm_running_and_a_marker_guards_the_setup(repo, fake):  # noqa: F811
    assert job.main(["smoke", "--keep"]) == 0
    assert labvm.VM().provider.get("lab-myrepo").state == "running"
    assert "test -f ~/.whetstone/setup-" in remote(fake)[0]


def test_a_failed_job_still_fetches_writes_the_manifest_and_deletes(repo, fake, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_EXIT", "3")
    monkeypatch.setattr(job, "setup", lambda *a: 0)
    assert job.main(["bench"]) == 3
    out = next((repo / "local" / "runs").iterdir())
    assert json.loads((out / "manifest.json").read_text())["exit"] == 3
    assert labvm.VM().provider.get("lab-myrepo") is None


def test_a_failed_setup_runs_nothing_and_deletes_the_vm(repo, fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr(job, "setup", lambda *a: 7)
    assert job.main(["bench"]) == 7
    assert not any("timeout" in c for c in remote(fake)) and not (repo / "local").exists()
    assert labvm.VM().provider.get("lab-myrepo") is None


def test_no_job_lists_them_and_an_unknown_one_is_refused(repo, capsys):
    assert job.main([]) == 0
    assert capsys.readouterr().out.split() == ["bench", "smoke", "jailed"]
    with pytest.raises(SystemExit, match="no job 'nope'"):
        job.main(["nope"])


def test_a_repo_without_the_file_is_told_so(fake, monkeypatch):  # noqa: F811
    monkeypatch.chdir(fake)
    with pytest.raises(SystemExit, match="whetstone.toml"):
        job.main(["bench"])


def test_secrets_reach_the_vm_on_stdin_only_and_a_missing_one_starts_nothing(repo, fake, monkeypatch):  # noqa: F811
    assert job.main(["smoke"]) == 0
    assert any("cat > ~/.whetstone/env" in c[-1] for c in calls(fake))
    assert "s3cret" not in (fake / "calls.log").read_text()
    monkeypatch.delenv("MY_TOKEN")
    (fake / "calls.log").unlink()
    with pytest.raises(SystemExit, match="MY_TOKEN"):
        job.main(["smoke"])
    assert calls(fake) == []
    (repo / ".env").write_text("MY_TOKEN='from the file'\n")                    # the repo's .env also supplies it
    assert job.secrets(repo, ["MY_TOKEN"]) == {"MY_TOKEN": "from the file"}


def test_a_sandboxed_job_runs_in_the_jail_without_network_or_secrets(repo, fake):  # noqa: F811
    assert job.main(["jailed"]) == 0
    setup, run = remote(fake)
    assert "base-setup.sh --sandbox org/model-a" in setup
    assert run.startswith("cd ~/myrepo && timeout --signal=TERM --kill-after=60 120m docker run --rm ")
    assert "--network none" in run and '--tmpfs "$HOME/.whetstone"' in run and '-v "$HOME:$HOME:ro"' in run
    assert '-v "$HOME/myrepo:$HOME/myrepo"' in run and run.endswith("lab-jail bash -lc 'python untrusted.py'")
    out = next((repo / "local" / "runs").iterdir())
    assert json.loads((out / "manifest.json").read_text())["sandbox"] is True


def test_exec_runs_an_ad_hoc_command_and_leaves_the_vm_until_stop(repo, fake, capsys):  # noqa: F811
    assert job.main(["exec", "nvidia-smi", "-L"]) == 0
    assert remote(fake)[-1].endswith("120m bash -lc '. ~/.whetstone/env; nvidia-smi -L'")
    assert job.main(["exec", "make && ./a.out"]) == 0                           # one argument is a shell line
    assert remote(fake)[-1].endswith("bash -lc '. ~/.whetstone/env; make && ./a.out'")
    assert not (repo / "local").exists()                                        # no manifest for ad hoc commands
    assert labvm.VM().provider.get("lab-myrepo").state == "running"
    assert job.main(["stop"]) == 0 and "billing ended" in capsys.readouterr().out
    assert labvm.VM().provider.get("lab-myrepo") is None
    with pytest.raises(SystemExit, match="exec needs a command"):
        job.main(["exec"])


def test_a_failed_fetch_still_writes_the_manifest_and_deletes_the_vm(repo, fake, monkeypatch):  # noqa: F811
    def no_dir(*a, **k):
        raise labvm.ProviderError("rsync: no such directory")
    monkeypatch.setattr(labvm, "fetch", no_dir)
    assert job.main(["bench"]) == 0
    assert (next((repo / "local" / "runs").iterdir()) / "manifest.json").exists()
    assert labvm.VM().provider.get("lab-myrepo") is None
