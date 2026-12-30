"""lab.infra.cloud.vm against a fake `nebius` CLI, ssh and rsync on PATH: the lifecycle it drives, not the cloud."""

from __future__ import annotations

import json
import os
import types
import shutil
import stat

import pytest

from evals.targets import target_spec
from lab.infra.cloud import vm as labvm
from whetstone.gpu import vm as gpu_vm
from whetstone.gpu.providers import ProviderError, nebius
from tests.whetstone.test_lab_nebius import FAKE as FAKE_NEBIUS

FAKE_TOOL = r'''#!/usr/bin/env python3
import json, os, sys
open(os.environ["FAKE_LOG"], "a").write(json.dumps([os.path.basename(sys.argv[0])] + sys.argv[1:]) + "\n")
# FAKE_EXIT applies to the user's command only (the one that cd's into the repo), not to ssh probes
sys.exit(int(os.environ.get("FAKE_EXIT", "0")) if any(a.startswith("cd ") for a in sys.argv) else 0)
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    fake_again(tmp_path, monkeypatch)
    monkeypatch.setattr(gpu_vm, "left_s", lambda vm: 180 * 60.0)    # every VM here is armed with three hours left
    return tmp_path


def fake_again(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in (("nebius", FAKE_NEBIUS), ("ssh", FAKE_TOOL), ("rsync", FAKE_TOOL)):
        p = bin_dir / name
        p.write_text(body)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_STATE", str(tmp_path / "state.json"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.log"))
    monkeypatch.delenv("LAB_VM_PROVIDER", raising=False)
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAAA lab\n")
    monkeypatch.setenv("LAB_VM_KEYFILE", str(tmp_path / "key.pub"))
    monkeypatch.setattr(gpu_vm, "KNOWN_HOSTS_DIR", tmp_path / "kh")
    monkeypatch.setattr(gpu_vm, "POLL_S", 0.0)
    monkeypatch.setattr(gpu_vm, "_spawn_watchdog", _fake_spawn)     # the watchdog: recorded, never spawned
    monkeypatch.setattr(labvm.os, "kill", lambda pid, sig: None)   # its pid is made up: disarm must not signal a real one
    monkeypatch.setattr(gpu_vm, "SSH_TIMEOUT_S", 0.05)


SPAWNED: list = []


def _fake_spawn(argv, log, vm=None):
    SPAWNED.append(argv)
    return 4242


def calls(tmp_path):
    log = tmp_path / "calls.log"
    return [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []


def test_start_creates_an_absent_vm(fake):
    vm = gpu_vm.VM(name="t1")
    record = gpu_vm.start(vm)
    assert record.state == "running" and record.ip == "203.0.113.9"
    create = next(c for c in calls(fake) if c[:3] == ["compute", "instance", "create"])
    assert create[create.index("--resources-preset") + 1] == vm.provider.type.split("/")[1]


def kinds(tmp_path):
    return [c[2] for c in calls(tmp_path) if c[:2] == ["compute", "instance"] and c[2] != "list"]


def test_stop_deletes_the_vm_and_its_known_hosts(fake):
    vm = gpu_vm.VM(name="t2")
    gpu_vm.start(vm)
    vm.known_hosts.parent.mkdir(parents=True, exist_ok=True)
    vm.known_hosts.write_text("x")
    gpu_vm.stop(vm)
    assert vm.provider.get("t2") is None and not vm.known_hosts.exists()
    assert kinds(fake) == ["create", "delete"]


def test_stop_retries_a_failed_provider_call(fake, monkeypatch):
    vm = gpu_vm.VM(name="t2r")
    gpu_vm.start(vm)
    real, failed = type(vm.provider).delete, []

    def flaky(self, name):
        if not failed:
            failed.append(name)
            raise ProviderError("nebius compute instance delete: TLS handshake timeout")
        real(self, name)
    monkeypatch.setattr(type(vm.provider), "delete", flaky)
    gpu_vm.stop(vm)
    assert failed == ["t2r"] and vm.provider.get("t2r") is None


def test_stop_keeping_the_disk_stops_and_start_resumes(fake):
    vm = gpu_vm.VM(name="t2k")
    gpu_vm.start(vm)
    gpu_vm.stop(vm, keep_disk=True)
    gpu_vm.stop(vm, keep_disk=True)                     # already stopped: nothing more is asked
    assert vm.provider.get("t2k").state == "stopped"
    gpu_vm.start(vm)
    assert kinds(fake) == ["create", "stop", "start"]


def test_stop_deletes_a_stopped_vm_and_is_a_no_op_when_absent(fake):
    gpu_vm.stop(gpu_vm.VM(name="t3"))
    vm = gpu_vm.VM(name="t3b")
    gpu_vm.start(vm)
    gpu_vm.stop(vm, keep_disk=True)
    gpu_vm.stop(vm)
    gpu_vm.stop(vm)
    assert kinds(fake) == ["create", "stop", "delete"]


def test_cli_stop_deletes_unless_keep_disk(fake, monkeypatch, capsys):
    monkeypatch.setenv("LAB_VM", "t3c")
    gpu_vm.start(gpu_vm.VM())
    assert labvm.main(["stop", "--keep-disk"]) == 0 and "disk is kept" in capsys.readouterr().out
    assert gpu_vm.VM().provider.get("t3c").state == "stopped"
    assert labvm.main(["stop"]) == 0 and "deleted" in capsys.readouterr().out
    assert gpu_vm.VM().provider.get("t3c") is None


def test_run_pushes_runs_in_repo_dir_and_fetches(fake, monkeypatch):
    monkeypatch.setenv("LAB_ENGINE_REPO", str(labvm.engine_paths.ENV_ROOT))     # its sha ships as ENGINE_GIT_SHA
    monkeypatch.setattr(target_spec, "_cache", {})                                # a target loaded earlier ignores it
    vm = gpu_vm.VM(name="t4", remote_dir="~/repo")
    local = fake / "out"
    assert labvm.run(vm, "python -m lab.profile.served_engine_profile", fetch_dir="lab/runs", local=local) == 0
    log = calls(fake)
    rsyncs = [c for c in log if c[0] == "rsync"]
    assert rsyncs[0][-1] == "lab@203.0.113.9:~/repo/" and rsyncs[2][-1] == "lab@203.0.113.9:~/Whetstone/"   # the engine, this environment
    assert all(any(a.startswith("--files-from=") for a in r) and "--delete" not in r for r in (rsyncs[0], rsyncs[2]))
    assert rsyncs[1][-1] == rsyncs[3][-1] == "lab@203.0.113.9:~/.whetstone/"                             # what each push carried
    assert rsyncs[4][-2] == "lab@203.0.113.9:~/repo/lab/runs/"
    sshs = [c for c in log if c[0] == "ssh"]
    prunes = [c[-1] for c in sshs if "comm -23" in c[-1]]
    assert "(cd ~/repo && xargs -0 rm -f)" in prunes[0] and "~/.whetstone/files-Whetstone.new" in prunes[1]
    cmd = [c for c in sshs if c[-1].startswith("cd ")][-1][-1]
    assert cmd.startswith("cd ~/repo && ENGINE_GIT_SHA=")
    assert cmd.endswith('PATH="$HOME/Whetstone/bin:$HOME/repo/.venv/bin:$PATH" timeout --signal=TERM --kill-after=60 180m python -m lab.profile.served_engine_profile')
    assert any(a.startswith("UserKnownHostsFile=") and a.endswith("t4.known_hosts") for a in sshs[-1])
    assert vm.provider.get("t4").state == "running"                 # the VM stays running afterwards



def test_run_pushes_a_customers_target_and_hands_it_to_the_command(fake, monkeypatch):
    rel = "local/customers/c/target.toml"
    monkeypatch.setattr(labvm, "target_rel", lambda: rel)
    assert labvm.run(gpu_vm.VM(name="t4t", remote_dir="~/repo"), "bash setup.sh") == 0
    log = calls(fake)
    assert [c for c in log if c[0] == "rsync"][4][-2:] == [str(labvm.engine_paths.ENV_ROOT / rel),
                                                         f"lab@203.0.113.9:~/Whetstone/{rel}"]
    cmd = [c for c in log if c[0] == "ssh" and c[-1].startswith("cd ")][-1][-1]
    assert " LAB_TARGET=local/customers/c/target.toml " in cmd

def test_run_in_the_environment_dir(fake, monkeypatch):
    from whetstone.records import ledger
    monkeypatch.setattr(ledger, "ROOT", fake / "ledger")
    monkeypatch.delenv("LAB_STORE", raising=False)
    vm = gpu_vm.VM(name="t4e", remote_dir="~/repo", env_dir="~/env")
    assert labvm.run(vm, "lab regimes run all --url http://localhost:8000", fetch_dir="out", local=fake / "o",
                     where="env") == 0
    log = calls(fake)
    cmd = [c for c in log if c[0] == "ssh" and c[-1].startswith("cd ")][-1][-1]
    assert cmd.startswith("cd ~/env && ") and 'PATH="$HOME/env/bin:$HOME/repo/.venv/bin:$PATH" timeout --signal=TERM --kill-after=60 180m lab regimes' in cmd
    rsyncs = [c for c in log if c[0] == "rsync"]
    assert [r[-2] for r in rsyncs[-3:]] == ["lab@203.0.113.9:~/env/out/", "lab@203.0.113.9:~/env/local/ledger/",
                                            "lab@203.0.113.9:~/env/local/runs/"]      # a lab run is always brought home
    assert "--exclude=workspace/" in rsyncs[-1]


def test_collect_merges_the_vms_ledger(fake, monkeypatch):
    from whetstone.records import ledger
    monkeypatch.setattr(ledger, "ROOT", fake / "ledger")
    monkeypatch.delenv("LAB_STORE", raising=False)
    remote = fake / "vm-ledger"
    rec = ledger.append({"kind": "note", "run": "on-vm"}, remote)
    def fetch(vm, record, path, local, base=None, *extra):
        if path == "local/ledger":
            shutil.copytree(remote, local, dirs_exist_ok=True)
    monkeypatch.setattr(gpu_vm, "fetch", fetch)
    labvm.collect(gpu_vm.VM(name="t4c"), None)
    assert [r["id"] for r in ledger.records(fake / "ledger")] == [rec["id"]]


def test_start_arms_the_vm_for_twelve_hours(fake, monkeypatch):
    monkeypatch.undo(); fake_again(fake, monkeypatch)               # the real left_s
    monkeypatch.setenv("LAB_VM", "t4k")
    vm = gpu_vm.VM()
    with pytest.raises(ProviderError, match="not armed"):           # not armed: nothing runs
        labvm.run(vm, "true")
    assert labvm.main(["start"]) == 0
    pid, deadline = gpu_vm._watchdog_file(vm).read_text().split()
    assert pid == "4242" and 719 * 60 < float(deadline) - labvm.time.time() <= 720 * 60 + 1
    assert SPAWNED[-1][-3:-1] == ["watchdog", "--deadline"]
    assert any("shutdown -h +720" in c[-1] for c in calls(fake) if c[0] == "ssh")
    assert labvm.run(vm, "true") == 0                               # a command gets the time that is left
    assert [c for c in calls(fake) if c[0] == "ssh" and c[-1].startswith("cd ")][-1][-1].endswith(("719m true", "720m true"))
    assert float(gpu_vm._watchdog_file(vm).read_text().split()[1]) == float(deadline)      # run does not re-arm


def test_watchdog_loads_its_provider_before_it_waits(fake, monkeypatch):
    monkeypatch.setenv("LAB_VM", "t4p")
    loaded = []
    monkeypatch.setattr(gpu_vm.providers, "load", lambda name: loaded.append(name) or types.SimpleNamespace(get=lambda n: None))
    monkeypatch.setattr(gpu_vm.time, "sleep", lambda s: loaded.append("sleep"))
    assert gpu_vm.watchdog(gpu_vm.time.time() + 60) == 0
    assert loaded == ["nebius", "sleep"]


def test_watchdog_deletes_a_running_vm_at_its_deadline(fake, monkeypatch):
    vm = gpu_vm.VM(name="t4w")
    gpu_vm.start(vm)
    assert vm.provider.get("t4w").state == "running"
    gpu_vm.KNOWN_HOSTS_DIR.mkdir(parents=True, exist_ok=True)
    gpu_vm._watchdog_file(vm).write_text(f"{os.getpid()} 0\n")      # the armed file names the watchdog itself
    monkeypatch.setenv("LAB_VM", "t4w")
    assert gpu_vm.watchdog(labvm.time.time() - 1) == 0               # must not SIGTERM itself on the way
    assert vm.provider.get("t4w") is None and not gpu_vm._watchdog_file(vm).exists()


def test_run_deletes_the_vm_when_asked(fake):
    vm = gpu_vm.VM(name="t4d", remote_dir="~/repo")
    assert labvm.run(vm, "true", keep=False) == 0
    assert vm.provider.get("t4d") is None and not gpu_vm._watchdog_file(vm).exists()     # stop disarms it


def test_run_returns_the_remote_exit_code_and_still_fetches(fake, monkeypatch):
    monkeypatch.setenv("FAKE_EXIT", "3")
    assert labvm.run(gpu_vm.VM(name="t5"), "false", fetch_dir="lab/runs", local=fake / "out") == 3
    assert any(c[0] == "rsync" and c[-2].endswith("lab/runs/") for c in calls(fake))


def test_login_defaults_to_the_provider(fake, monkeypatch):
    assert gpu_vm.VM().login == "lab"


def test_provider_reads_env_at_construction(fake, monkeypatch):
    monkeypatch.setenv("LAB_VM_TYPE", "gpu-h200-sxm/2gpu-32vcpu-400gb")
    gpu_vm.start(gpu_vm.VM(name="t20"))
    create = next(c for c in calls(fake) if c[:3] == ["compute", "instance", "create"])
    assert create[create.index("--resources-preset") + 1] == "2gpu-32vcpu-400gb"
    monkeypatch.setenv("LAB_VM_TYPE", "2gpu-32vcpu-400gb")
    with pytest.raises(ProviderError, match="PLATFORM/PRESET"):
        gpu_vm.start(gpu_vm.VM(name="t21"))


def test_cli_status_types_and_separator(fake, capsys, monkeypatch):
    assert labvm.main(["status"]) == 0
    assert "absent" in capsys.readouterr().out
    assert labvm.main(["types"]) == 0
    assert "gpu-h200-sxm: 1gpu-16vcpu-200gb" in capsys.readouterr().out
    seen = {}
    monkeypatch.setattr(labvm, "run", lambda vm, command, **kw: seen.setdefault("cmd", command) and 0)
    labvm.main(["run", "--", "pytest", "--", "tests"])
    assert seen["cmd"] == "pytest -- tests"


def test_missing_cli_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ProviderError, match="not installed"):
        nebius.Nebius().get("t7")


def test_unknown_provider(monkeypatch):
    monkeypatch.setenv("LAB_VM_PROVIDER", "nimbus")
    with pytest.raises(ProviderError, match="unknown provider"):
        gpu_vm.VM()


def test_ssh_uses_the_private_half_of_the_keyfile(fake, monkeypatch):
    monkeypatch.setenv("LAB_VM_KEYFILE", "~/.ssh/lab_ed25519.pub")
    opts = gpu_vm.VM().ssh_opts
    assert opts[:2] == ["-i", os.path.expanduser("~/.ssh/lab_ed25519")]


def test_rsync_quotes_a_keyfile_path_with_spaces(fake, monkeypatch):
    import shlex
    key = fake / "A B" / "lab key.pub"
    key.parent.mkdir()
    key.write_text("ssh-ed25519 AAAA lab\n")
    monkeypatch.setenv("LAB_VM_KEYFILE", str(key))
    labvm.run(gpu_vm.VM(name="t5"), "true")
    e = next(c for c in calls(fake) if c[0] == "rsync")[3]
    assert shlex.split(e)[1:3] == ["-i", str(fake / "A B" / "lab key")]


def test_run_reports_a_vm_stopped_under_the_command(fake, monkeypatch, capsys):
    vm = gpu_vm.VM(name="t9")
    real_ssh = gpu_vm.ssh

    def preempting_ssh(vm_, record, command, **kw):
        if command.startswith("cd "):                  # the provider takes the VM back mid-command
            vm_.provider.stop(vm_.name)
            return labvm.subprocess.CompletedProcess([], 255)
        return real_ssh(vm_, record, command, **kw)
    monkeypatch.setattr(gpu_vm, "ssh", preempting_ssh)
    assert labvm.run(vm, "true", fetch_dir="lab/runs", local=fake / "out") == 255
    assert "stopped under the command" in capsys.readouterr().err
    assert not any(c[0] == "rsync" and c[-2].endswith("lab/runs/") for c in calls(fake))    # no fetch from a stopped VM
    assert not gpu_vm._watchdog_file(vm).exists()
    assert vm.provider.get("t9").state == "stopped"                  # its disk is kept for the restart


def test_setup_runs_the_script_the_target_names_for_its_engine(fake, monkeypatch):
    monkeypatch.delenv("LAB_TARGET", raising=False)
    assert labvm.setup_script() == labvm.SETUP
    monkeypatch.setenv("LAB_TARGET", "evals/targets/inference-server.toml")
    assert labvm.setup_script() == labvm.SETUP
    monkeypatch.setenv("LAB_TARGET", "evals/targets/insystem.toml")
    assert labvm.setup_script() == "evals/targets/insystem-vm-setup.sh"
    vm = gpu_vm.VM(name="t12")
    gpu_vm.arm(vm, gpu_vm.start(vm), 60)
    assert labvm.setup(vm) == 0
    assert any(c[0] == "ssh" and "insystem-vm-setup.sh" in c[-1] for c in calls(fake))


def test_a_vm_that_stopped_under_a_session_is_started_and_set_up_again_under_the_deadline_it_had(fake, monkeypatch):
    monkeypatch.setattr(gpu_vm, "LOST_WAIT_S", 0.0)
    vm = gpu_vm.VM(name="t10")
    gpu_vm.arm(vm, gpu_vm.start(vm), 60)
    armed = gpu_vm._watchdog_file(vm).read_text()
    assert labvm.restart(vm) is False                                # it is running: the session failed otherwise
    vm.provider.stop(vm.name)
    assert labvm.restart(vm) is True and vm.provider.get("t10").state == "running"
    assert any(c[0] == "ssh" and "vm-setup.sh" in c[-1] for c in calls(fake))
    assert gpu_vm._watchdog_file(vm).read_text() == armed             # the deadline it had
    vm.provider.stop(vm.name)
    monkeypatch.setattr(gpu_vm, "left_s", lambda vm: 0.0)             # its deadline has passed
    assert labvm.restart(vm) is False and vm.provider.get("t10").state == "stopped"


def test_a_vm_that_stops_again_in_its_setup_is_deleted(fake, monkeypatch):
    monkeypatch.setattr(gpu_vm, "LOST_WAIT_S", 0.0)
    vm = gpu_vm.VM(name="t11")
    gpu_vm.arm(vm, gpu_vm.start(vm), 60)
    vm.provider.stop(vm.name)
    real_ssh = gpu_vm.ssh

    def preempting_ssh(vm_, record, command, **kw):
        if "vm-setup.sh" in command:
            vm_.provider.stop(vm_.name)
            return labvm.subprocess.CompletedProcess([], 255)
        return real_ssh(vm_, record, command, **kw)
    monkeypatch.setattr(gpu_vm, "ssh", preempting_ssh)
    assert labvm.restart(vm) is False and vm.provider.get("t11") is None     # nothing left billing


def _nebius(monkeypatch, instances):
    from whetstone.gpu.providers import nebius
    seen = []

    def cli(self, *args):
        seen.append(args)
        if args[:3] == ("compute", "instance", "list"):
            return json.dumps({"items": instances})
        if args[:3] == ("vpc", "subnet", "list"):
            return json.dumps({"items": [{"metadata": {"id": "sub1"}}]})
        return "{}"
    monkeypatch.setattr(nebius.Nebius, "_cli", cli)
    return nebius.Nebius(), seen


def test_nebius_spot_creates_a_preemptible_vm_that_stops(tmp_path, monkeypatch):
    key = tmp_path / "k.pub"
    key.write_text("ssh-ed25519 AAA")
    for spot in (True, False):
        p, seen = _nebius(monkeypatch, [])
        p.create("n1", str(key), spot)
        create = next(a for a in seen if a[:3] == ("compute", "instance", "create"))
        flags = ("--follows-spot-price", "--preemptible-on-preemption", "stop", "--recovery-policy", "fail")
        assert (create[-5:] == flags) is spot and ("--follows-spot-price" in create) is spot   # Nebius: "fail" only


def test_cli_start_refuses_a_vm_created_at_the_other_price_and_start_takes_it_as_it_is(monkeypatch):
    monkeypatch.setenv("LAB_VM", "n2")
    for state in ("STOPPED", "RUNNING"):
        inst = {"metadata": {"name": "n2", "id": "i2"}, "spec": {"preemptible": {"on_preemption": "stop"}},
                "status": {"state": state, "network_interfaces": [{"public_ip_address": {"address": "203.0.113.9/32"}}]}}
        p, seen = _nebius(monkeypatch, [inst])
        assert p.get("n2").detail == f"{state.lower()} spot"
        with pytest.raises(ProviderError, match="created spot"):
            labvm.main(["start", "--on-demand"])
        assert not any(a[:3] == ("compute", "instance", "start") for a in seen)
    assert gpu_vm.start(gpu_vm.VM(name="n2", provider=p), spot=False).spot is True      # running: returned as it is


def test_start_creates_at_the_spot_price_unless_told_otherwise(fake):
    for name, spot in (("s1", True), ("s2", False)):
        gpu_vm.start(gpu_vm.VM(name=name), spot=spot)
        create = [c for c in calls(fake) if c[:3] == ["compute", "instance", "create"]][-1]
        assert ("--follows-spot-price" in create) is spot
    gpu_vm.start(gpu_vm.VM(name="s3"))
    assert "--follows-spot-price" in [c for c in calls(fake) if c[:3] == ["compute", "instance", "create"]][-1]


def test_a_dropped_session_on_a_running_vm_still_fetches_and_deletes(fake, monkeypatch):
    monkeypatch.setenv("FAKE_EXIT", "255")              # ssh dropped, but the VM never stopped
    monkeypatch.setattr(gpu_vm, "LOST_WAIT_S", 0.0)
    assert labvm.run(gpu_vm.VM(name="t10"), "true", fetch_dir="lab/runs", local=fake / "out", keep=False) == 255
    assert any(c[0] == "rsync" and c[-2].endswith("lab/runs/") for c in calls(fake))
    assert kinds(fake) == ["create", "delete"]


def test_a_provider_error_after_a_dropped_session_still_deletes(fake, monkeypatch):
    vm = gpu_vm.VM(name="t11")
    real_get, n = type(vm.provider).get, {"calls": 0}

    def flaky_get(self, name):
        n["calls"] += 1
        if n["calls"] == 3:                             # the one call _lost makes
            raise ProviderError("api hiccup")
        return real_get(self, name)
    monkeypatch.setenv("FAKE_EXIT", "255")
    monkeypatch.setattr(type(vm.provider), "get", flaky_get)
    assert labvm.run(vm, "true", keep=False) == 255
    assert real_get(vm.provider, "t11") is None


def test_push_carries_a_complete_reference_so_the_vm_need_not_rebuild_it(fake, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from evals.targets import target_spec
    ref = tmp_path / "local" / "equiv" / "ref"
    ref.mkdir(parents=True)
    monkeypatch.setattr(target_spec, "load", lambda: SimpleNamespace(reference_dir=ref, engine_repo=tmp_path))
    monkeypatch.setattr(labvm.engine_paths, "ENV_ROOT", tmp_path)
    monkeypatch.setenv("LAB_ENGINE_REPO", str(tmp_path))
    vm = gpu_vm.VM(name="t4", remote_dir="~/repo")
    record = vm.provider.create("t4", vm.keyfile, True, None) or vm.provider.get("t4")
    labvm.push(vm, record)
    assert len([c for c in calls(fake) if c[0] == "rsync"]) == 4                  # incomplete: left for the VM
    (ref / "meta.json").write_text("{}")
    labvm.push(vm, record)
    last = [c for c in calls(fake) if c[0] == "rsync"][-1]
    assert last[-2:] == [f"{ref}/", "lab@203.0.113.9:~/Whetstone/local/equiv/ref/"]


def test_a_push_carries_git_files_and_named_ignored_ones_but_no_agent_worktrees(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name in ("a.py", ".gitignore", ".env", ".claude/x.json", "evals/traces/t/heldout.jsonl", "evals/traces/t/seen.jsonl",
                 "target/built"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("heldout.jsonl\ntarget/\n" if name == ".gitignore" else "x")
    assert gpu_vm.files(tmp_path) == [".gitignore", "a.py", "evals/traces/t/seen.jsonl"]
    assert "evals/traces/t/heldout.jsonl" in gpu_vm.files(tmp_path, also=("evals/traces/*/heldout.jsonl",))
