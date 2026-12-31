"""whetstone.gpu.gpu_job against the fake cloud of test_lab_vm: another repo's whetstone.toml job on a GPU VM."""

from __future__ import annotations

import json
import subprocess

import pytest

import whetstone
from whetstone.gpu import gpu_job
from whetstone.gpu import vm as gpu_vm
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
    for k in ("WHETSTONE_VM", "LAB_VM_DIR", "WHETSTONE_VM_TYPE"):
        monkeypatch.setenv(k, "")            # recorded, so what gpu_job.main sets is undone after the test
        monkeypatch.delenv(k)
    monkeypatch.setenv("MY_TOKEN", "s3cret value")
    monkeypatch.setattr(gpu_job, "WAIT_S", 0.0)
    monkeypatch.chdir(root)
    return root


def remote(fake_dir):
    """The commands run on the VM, in order, without the ssh probes."""
    return [c[-1] for c in calls(fake_dir) if c[0] == "ssh" and c[-1] != "true" and "shutdown" not in c[-1]
            and "cat > ~/.whetstone/env" not in c[-1] and "comm -23" not in c[-1]]


def test_a_job_is_pushed_set_up_run_fetched_and_the_vm_deleted(repo, fake):  # noqa: F811
    assert gpu_job.main(["bench"]) == 0
    log = calls(fake)
    create = next(c for c in log if c[:3] == ["compute", "instance", "create"])
    assert create[create.index("--resources-preset") + 1] == "1gpu-8vcpu-32gb"           # [vm] type
    rsyncs = [c for c in log if c[0] == "rsync"]
    assert rsyncs[0][-1] == "lab@203.0.113.9:~/myrepo/" and rsyncs[0][-2] == f"{repo}/"
    assert any(a.startswith("--files-from=") for a in rsyncs[0]) and "--delete" not in rsyncs[0]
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
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None                                   # billing ended


def test_keep_leaves_the_vm_running_and_a_marker_guards_the_setup(repo, fake):  # noqa: F811
    assert gpu_job.main(["smoke", "--keep"]) == 0
    assert gpu_vm.VM().provider.get("whetstone-myrepo").state == "running"
    assert "test -f ~/.whetstone/setup-" in remote(fake)[0]


def test_a_failed_job_still_fetches_writes_the_manifest_and_deletes(repo, fake, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_EXIT", "3")
    monkeypatch.setattr(gpu_job, "setup", lambda *a: 0)
    assert gpu_job.main(["bench"]) == 3
    out = next((repo / "local" / "runs").iterdir())
    assert json.loads((out / "manifest.json").read_text())["exit"] == 3
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None


def test_a_failed_setup_runs_nothing_and_deletes_the_vm(repo, fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gpu_job, "setup", lambda *a: 7)
    assert gpu_job.main(["bench"]) == 7
    assert not any("timeout" in c for c in remote(fake)) and not (repo / "local").exists()
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None


def test_no_job_lists_them_and_an_unknown_one_is_refused(repo, capsys):
    assert gpu_job.main([]) == 0
    assert capsys.readouterr().out.split() == ["bench", "smoke", "jailed"]
    with pytest.raises(SystemExit, match="no job 'nope'"):
        gpu_job.main(["nope"])


def test_a_repo_without_the_file_is_told_so(fake, monkeypatch):  # noqa: F811
    monkeypatch.chdir(fake)
    with pytest.raises(SystemExit, match="whetstone.toml"):
        gpu_job.main(["bench"])


def test_secrets_reach_the_vm_on_stdin_only_and_a_missing_one_starts_nothing(repo, fake, monkeypatch):  # noqa: F811
    assert gpu_job.main(["smoke"]) == 0
    assert any("cat > ~/.whetstone/env" in c[-1] for c in calls(fake))
    assert "s3cret" not in (fake / "calls.log").read_text()
    monkeypatch.delenv("MY_TOKEN")
    (fake / "calls.log").unlink()
    with pytest.raises(SystemExit, match="MY_TOKEN"):
        gpu_job.main(["smoke"])
    assert calls(fake) == []
    (repo / ".env").write_text("MY_TOKEN='from the file'\n")                    # the repo's .env also supplies it
    assert gpu_job.secrets(repo, ["MY_TOKEN"]) == {"MY_TOKEN": "from the file"}


def test_a_sandboxed_job_runs_in_the_jail_without_network_or_secrets(repo, fake):  # noqa: F811
    assert gpu_job.main(["jailed"]) == 0
    setup, run = remote(fake)
    assert "base-setup.sh --sandbox org/model-a" in setup
    assert run.startswith("cd ~/myrepo && timeout --signal=TERM --kill-after=60 120m docker run --rm ")
    assert "--network none" in run and '--tmpfs "$HOME/.whetstone"' in run and '-v "$HOME:$HOME:ro"' in run
    assert '-v "$HOME/myrepo:$HOME/myrepo"' in run and run.endswith("whetstone-jail bash -lc 'python untrusted.py'")
    out = next((repo / "local" / "runs").iterdir())
    assert json.loads((out / "manifest.json").read_text())["sandbox"] is True


def test_exec_runs_an_ad_hoc_command_and_leaves_the_vm_until_stop(repo, fake, capsys):  # noqa: F811
    assert gpu_job.main(["exec", "nvidia-smi", "-L"]) == 0
    assert remote(fake)[-1].endswith("120m bash -lc '. ~/.whetstone/env; nvidia-smi -L'")
    assert gpu_job.main(["exec", "make && ./a.out"]) == 0                           # one argument is a shell line
    assert remote(fake)[-1].endswith("bash -lc '. ~/.whetstone/env; make && ./a.out'")
    assert not (repo / "local").exists()                                        # no manifest for ad hoc commands
    assert gpu_vm.VM().provider.get("whetstone-myrepo").state == "running"
    assert gpu_job.main(["stop"]) == 0 and "billing ended" in capsys.readouterr().out
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None
    with pytest.raises(SystemExit, match="exec needs a command"):
        gpu_job.main(["exec"])


def test_a_failed_fetch_still_writes_the_manifest_and_deletes_the_vm(repo, fake, monkeypatch):  # noqa: F811
    def no_dir(*a, **k):
        raise gpu_vm.ProviderError("rsync: no such directory")
    monkeypatch.setattr(gpu_vm, "fetch", no_dir)
    assert gpu_job.main(["bench"]) == 0
    assert (next((repo / "local" / "runs").iterdir()) / "manifest.json").exists()
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None


@pytest.fixture
def bare(fake, monkeypatch):  # noqa: F811
    """A directory with no whetstone.toml and no git."""
    root = fake / "Bare Dir"
    root.mkdir()
    for k in ("WHETSTONE_VM", "LAB_VM_DIR", "WHETSTONE_VM_TYPE"):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    monkeypatch.chdir(root)
    return root


def test_exec_and_stop_need_no_file_and_flags_stand_in_for_it(bare, fake):  # noqa: F811
    assert gpu_job.main(["--type", "gpu-l40s-a/1gpu-8vcpu-32gb", "--hours", "0.5", "exec", "nvidia-smi"]) == 0
    create = next(c for c in calls(fake) if c[:3] == ["compute", "instance", "create"])
    assert create[create.index("--resources-preset") + 1] == "1gpu-8vcpu-32gb"
    assert remote(fake)[-1] == ("cd ~/bare-dir && timeout --signal=TERM --kill-after=60 30m "
                                "bash -lc '. ~/.whetstone/env; nvidia-smi'")
    assert gpu_vm.VM().provider.get("whetstone-bare-dir").state == "running"         # names the cloud and a shell take
    assert gpu_job.main(["--name", "other", "exec", "true"]) == 0
    assert remote(fake)[-1].startswith("cd ~/other && ") and gpu_vm.VM().provider.get("whetstone-other").state == "running"
    assert gpu_job.main(["--name", "other", "stop"]) == 0
    assert gpu_vm.VM().provider.get("whetstone-other") is None


def test_a_worktree_takes_its_main_repos_name(repo, fake):  # noqa: F811
    tree = fake / "some-long-worktree-name"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", str(tree)], check=True)
    assert gpu_job.load(tree)["name"] == "myrepo"


def test_doctor_names_what_is_missing_and_starts_nothing(repo, fake, monkeypatch, capsys):  # noqa: F811
    assert gpu_job.main(["doctor"]) == 1                                            # the fixture's key has no private half
    assert "FAIL ssh key" in capsys.readouterr().out
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(fake / "good")], check=True)
    monkeypatch.setenv("WHETSTONE_VM_KEYFILE", str(fake / "good.pub"))
    assert gpu_job.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "jobs bench, smoke, jailed" in out and "whetstone-myrepo is absent" in out and "FAIL" not in out
    monkeypatch.delenv("MY_TOKEN")
    assert gpu_job.main(["doctor"]) == 1 and "MY_TOKEN" in capsys.readouterr().out
    assert not any(c[:3] == ["compute", "instance", "create"] for c in calls(fake))


def test_the_python_api_runs_a_command_and_a_named_job(repo, bare, fake):  # noqa: F811
    r = whetstone.run("python x.py", repo=bare, fetch="out", name="api", hours=1, label="try")
    assert r.exit == 0 and r.out.parent == bare / "local" / "runs" and r.out.name.endswith("-try-nogit")
    assert r.manifest["repo"] == "api" and r.manifest["run"] == "python x.py"
    assert remote(fake)[-1].endswith("60m bash -lc '. ~/.whetstone/env; python x.py'")
    assert gpu_vm.VM().provider.get("whetstone-api") is None                           # deleted unless keep
    r = whetstone.job("smoke", repo=repo, keep=True)
    assert r.exit == 0 and r.manifest["job"] == "smoke" and gpu_vm.VM().provider.get("whetstone-myrepo").state == "running"
    whetstone.stop(repo=repo)
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None


def test_a_push_carries_what_git_would_and_removes_only_what_an_earlier_push_carried(repo, fake):  # noqa: F811
    (repo / ".gitignore").write_text("target/\nlocal/\n")
    (repo / "target").mkdir()
    (repo / "target" / "built").write_text("x")
    (repo / "new.py").write_text("x")
    (repo / ".env").write_text("MY_TOKEN=x\n")
    (repo / ".claude").mkdir()
    (repo / ".claude" / "settings.local.json").write_text("{}")
    assert gpu_vm.files(repo) == [".gitignore", "new.py", "whetstone.toml"]        # no ignored files, .env or .claude
    assert gpu_job.main(["smoke", "--keep"]) == 0
    prune = next(c[-1] for c in calls(fake) if c[0] == "ssh" and "comm -23" in c[-1])
    assert "comm -23 ~/.whetstone/files-myrepo ~/.whetstone/files-myrepo.new" in prune
    assert "(cd ~/myrepo && xargs -0 rm -f)" in prune


def test_a_job_whose_vm_is_taken_away_is_run_again_once(repo, fake, monkeypatch):  # noqa: F811
    codes, lost = iter([255, 0]), iter([True])
    monkeypatch.setattr(gpu_job, "remote", lambda *a: next(codes))
    monkeypatch.setattr(gpu_vm, "_lost", lambda vm: next(lost, False))
    assert gpu_job.main(["smoke"]) == 0
    out = next((repo / "local" / "runs").iterdir())
    assert json.loads((out / "manifest.json").read_text())["attempts"] == 2
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None
    monkeypatch.setattr(gpu_job, "remote", lambda *a: 255)                          # taken away both times: the disk is kept
    monkeypatch.setattr(gpu_vm, "_lost", lambda vm: True)
    assert gpu_job.main(["bench"]) == 255
    assert gpu_vm.VM().provider.get("whetstone-myrepo").state == "stopped"


def test_the_manifest_carries_the_cost_when_the_price_is_known(repo, fake, monkeypatch):  # noqa: F811
    assert gpu_job.main(["smoke"]) == 0
    one = next((repo / "local" / "runs").iterdir())
    assert json.loads((one / "manifest.json").read_text())["cost"] is None
    monkeypatch.setenv("WHETSTONE_GPU_USD_PER_HOUR", "3.5")
    monkeypatch.setattr(gpu_job.time, "time", iter(range(1000, 100000, 1800)).__next__)   # every reading half an hour on
    assert gpu_job.main(["bench"]) == 0
    m = json.loads(next(d for d in (repo / "local" / "runs").iterdir() if d != one).joinpath("manifest.json").read_text())
    assert m["cost"] == {"usd": round(m["vm_seconds"] / 3600 * 3.5, 4), "usd_per_hour": 3.5} and m["vm_seconds"] >= 1800


def test_a_run_on_its_own_vm_leaves_the_repos_vm_alone(repo, fake):  # noqa: F811
    assert gpu_job.main(["smoke", "--keep"]) == 0                                   # the repo's VM, kept
    assert gpu_job.main(["--own-vm", "smoke"]) == 0
    creates = [c[c.index("--name") + 1] for c in calls(fake) if c[:3] == ["compute", "instance", "create"]]
    assert creates[0] == "whetstone-myrepo" and creates[1].startswith("whetstone-myrepo-") and len(creates) == 2
    assert gpu_vm.VM().provider.get(creates[1]) is None                          # its own VM is always deleted
    assert gpu_vm.VM().provider.get("whetstone-myrepo").state == "running"
    assert any(d.name.endswith(creates[1][-6:]) for d in (repo / "local" / "runs").iterdir())


def test_a_delete_the_network_refused_is_asked_again(repo, fake, monkeypatch):  # noqa: F811
    real, fails = gpu_vm.stop, iter([True, True])

    def flaky(vm, keep_disk=False):
        if next(fails, False):
            raise gpu_vm.ProviderError("dial tcp: i/o timeout")
        return real(vm, keep_disk)
    monkeypatch.setattr(gpu_vm, "stop", flaky)
    assert gpu_job.main(["smoke"]) == 0
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None


def test_a_changed_setup_script_is_run_again(repo, fake):  # noqa: F811
    def marker():
        return next(c for c in remote(fake)[::-1] if "test -f ~/.whetstone/setup-" in c).split()[2]
    (repo / "tools").mkdir()
    (repo / "tools" / "setup.sh").write_text("echo one\n")
    assert gpu_job.main(["smoke", "--keep"]) == 0
    first = marker()
    assert gpu_job.main(["smoke", "--keep"]) == 0 and marker() == first
    (repo / "tools" / "setup.sh").write_text("echo two\n")
    assert gpu_job.main(["smoke", "--keep"]) == 0 and marker() != first


def test_list_shows_every_lab_vm_and_stop_all_deletes_only_this_repos(repo, fake, capsys):  # noqa: F811
    provider = gpu_vm.VM().provider
    for name in ("whetstone-myrepo", "whetstone-myrepo-0a1b2c", "whetstone-myrepo2", "whetstone-other", "someone-elses"):
        provider.create(name, gpu_vm.VM().keyfile, True)
    assert gpu_job.main(["list"]) == 0
    out = capsys.readouterr().out
    assert all(n in out for n in ("whetstone-myrepo ", "whetstone-myrepo-0a1b2c", "whetstone-other")) and "someone-elses" not in out
    assert "gpu-h200-sxm/1gpu-16vcpu-200gb" in out and "min left" in out
    assert gpu_job.main(["stop", "--all"]) == 0
    assert sorted(r.name for r in provider.all()) == ["someone-elses", "whetstone-myrepo2", "whetstone-other"]


def test_a_run_waits_in_line_when_the_cloud_has_no_vm_to_give(repo, fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gpu_job, "QUEUE_POLL_S", 0.0)
    real, refusals = gpu_vm.start, iter(["quota exceeded for compute.instance.gpu.h200", "Not enough resources"])

    def full(vm, spot=True, account=None):
        if (why := next(refusals, None)):
            raise gpu_vm.ProviderError(f"nebius compute instance create: {why}")
        return real(vm, spot=spot, account=account)
    monkeypatch.setattr(gpu_vm, "start", full)
    assert gpu_job.main(["smoke"]) == 0 and next(refusals, None) is None
    monkeypatch.setattr(gpu_vm, "start", lambda vm, spot=True, account=None: (_ for _ in ()).throw(
        gpu_vm.ProviderError("permission denied")))                              # any other refusal is not waited on
    with pytest.raises(SystemExit, match="permission denied"):
        gpu_job.main(["smoke"])


def test_python_lists_the_lab_vms_and_stops_all_of_a_repos(repo, fake):  # noqa: F811
    provider = gpu_vm.VM().provider
    for name in ("whetstone-myrepo", "whetstone-myrepo-0a1b2c", "whetstone-other", "someone-elses"):
        provider.create(name, gpu_vm.VM().keyfile, True)
    seen = whetstone.vms()
    assert [v["name"] for v in seen] == ["whetstone-myrepo", "whetstone-myrepo-0a1b2c", "whetstone-other"]
    assert seen[0] == {"name": "whetstone-myrepo", "state": "running", "type": "gpu-h200-sxm/1gpu-16vcpu-200gb", "spot": False,
                       "minutes_left": 180}                                      # the fixture arms every VM for 3 h
    assert whetstone.stop(repo=repo, all=True) == ["whetstone-myrepo", "whetstone-myrepo-0a1b2c"]
    assert [v["name"] for v in whetstone.vms()] == ["whetstone-other"]


def test_a_detached_job_returns_at_once_and_is_collected_later(repo, fake, monkeypatch, capsys):  # noqa: F811
    assert gpu_job.main(["--detach", "bench"]) == 0
    launch = next(c[-1] for c in calls(fake) if c[0] == "ssh" and "setsid" in c[-1])
    assert launch.startswith("cd ~/myrepo && rm -rf ~/.whetstone/job && mkdir -p ~/.whetstone/job && (setsid nohup bash -c ")
    assert "echo $? > ~/.whetstone/job/exit; sudo shutdown -h now" in launch and "> ~/.whetstone/job/log 2>&1" in launch
    assert gpu_vm.VM().provider.get("whetstone-myrepo").state == "running"                      # nothing here deletes it
    assert not list(gpu_vm.KNOWN_HOSTS_DIR.glob("whetstone-myrepo.watchdog"))                  # no local deadline either
    out = next((repo / "local" / "runs").iterdir())
    m = json.loads((out / "manifest.json").read_text())
    assert m["exit"] is None and m["detached"] and m["vm"] == "whetstone-myrepo" and m["fetch"] == "local/bench"

    monkeypatch.setattr(gpu_job, "ended", lambda vm, record: None)                        # still going
    monkeypatch.setattr(gpu_vm, "ssh", lambda vm, record, command, **kw: subprocess.CompletedProcess([], 0, "step 3\n", ""))
    assert gpu_job.main(["status"]) == 0 and "running on whetstone-myrepo\nstep 3" in capsys.readouterr().out
    assert gpu_job.main(["collect"]) == 0 and "0 collected" in capsys.readouterr().out
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is not None

    gpu_vm.VM().provider.stop("whetstone-myrepo")                                              # the job ended: it powered off
    assert "ended or preempted" in gpu_job.status(repo, gpu_job.load(repo))
    monkeypatch.setattr(gpu_job, "ended", lambda vm, record: (3, m["began"] + 1800))
    monkeypatch.setenv("WHETSTONE_GPU_USD_PER_HOUR", "2")
    assert gpu_job.main(["collect"]) == 0 and "1 collected" in capsys.readouterr().out
    done = json.loads((out / "manifest.json").read_text())
    assert done["exit"] == 3 and done["vm_seconds"] == 1800 and done["cost"] == {"usd": 1.0, "usd_per_hour": 2.0}
    fetched = [c[-2] for c in calls(fake) if c[0] == "rsync" and c[-1].startswith(str(out))]
    assert fetched == ["lab@203.0.113.9:~/myrepo/local/bench/", "lab@203.0.113.9:~/.whetstone/job/"]
    assert gpu_vm.VM().provider.get("whetstone-myrepo") is None                                 # collected: deleted
    assert gpu_job.status(repo, gpu_job.load(repo)) == "no detached runs"


def test_a_detached_run_that_never_ended_is_collected_as_255(repo, fake, monkeypatch):  # noqa: F811
    assert gpu_job.main(["--detach", "--own-vm", "smoke"]) == 0
    out = next((repo / "local" / "runs").iterdir())
    name = json.loads((out / "manifest.json").read_text())["vm"]
    assert name.startswith("whetstone-myrepo-") and gpu_vm.VM().provider.get("whetstone-myrepo") is None
    gpu_vm.VM().provider.delete(name)                                                      # gone, results and all
    assert "is gone" in gpu_job.status(repo, gpu_job.load(repo))
    assert gpu_job.collect(repo, gpu_job.load(repo)) == 1
    assert json.loads((out / "manifest.json").read_text())["exit"] == 255


def test_python_detaches_and_collects(repo, fake, monkeypatch):  # noqa: F811
    r = whetstone.job("smoke", repo=repo, detach=True)
    assert r.exit is None and r.manifest["detached"] and whetstone.collect(repo=repo) == []     # the fake VM still "runs" it
    monkeypatch.setattr(gpu_job, "ended", lambda vm, record: (0, r.manifest["began"] + 60))
    (done,) = whetstone.collect(repo=repo)
    assert done.exit == 0 and done.out == r.out and gpu_vm.VM().provider.get("whetstone-myrepo") is None
