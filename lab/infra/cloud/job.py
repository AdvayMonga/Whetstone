"""A job of any repo's whetstone.toml on a GPU VM: start, push the repo, set up, run, fetch, delete.

  lab gpu [JOB] [--keep]      from the repo's root; no JOB lists them

whetstone.toml:
  name = "myrepo"                       # the VM is lab-NAME, the tree ~/NAME (default: the directory's name)
  [vm]     type = "platform/preset"     # default: the provider's; `lab vm types` lists them
           spot = true                  # default
           max_hours = 4                # default; the VM is deleted this long after the job starts
  [setup]  script = "tools/setup.sh"    # the repo's own, run in its tree after the base setup; idempotent
           models = ["org/name"]        # Hub models, each to ~/models/name
  [jobs.X] run = "..."                  # in the repo's tree, under a login shell
           fetch = "dir"                # brought back to local/runs/<time>-X-<commit>/, beside manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from lab.infra.cloud import vm as labvm
from lab.infra.cloud.providers import ProviderError, Record

FILE = "whetstone.toml"
BASE = Path(__file__).with_name("base-setup.sh")
STATE = "~/.whetstone"       # on the VM: the base script and the setup markers


def git(root: Path, *args: str) -> str | None:
    out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def setup(vm: labvm.VM, record: Record, spec: dict, minutes: int) -> int:
    """The base setup then the repo's script, once per VM and per version of either."""
    labvm._rsync(vm, str(BASE), f"{labvm.ssh_target(vm, record)}:{STATE}/")
    marker = f"{STATE}/setup-" + hashlib.sha256(BASE.read_bytes() + json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    steps = [f"bash {STATE}/{BASE.name} " + " ".join(shlex.quote(m) for m in spec.get("models", []))]
    if spec.get("script"):
        steps.append(f"cd {vm.remote_dir} && bash -lc {shlex.quote(spec['script'])}")
    return labvm.ssh(vm, record, f"test -f {marker} || {{ {' && '.join(steps)} && touch {marker}; }}", check=False,
                     timeout_s=minutes * 60).returncode


def run(root: Path, cfg: dict, name: str, keep: bool) -> int:
    job, spec = cfg["jobs"][name], cfg.get("vm", {})
    spot, minutes = spec.get("spot", True), int(spec.get("max_hours", 4) * 60)
    vm = labvm.VM()
    kept_disk = False
    try:
        record = labvm.start(vm, spot=spot)
        labvm.wait_ssh(vm, record)
        labvm.arm(vm, record, minutes)
        labvm._rsync(vm, "--delete", "--exclude=.git", "--filter=:- .gitignore", f"{root}/",
                     f"{labvm.ssh_target(vm, record)}:{vm.remote_dir}/")
        code = setup(vm, record, cfg.get("setup", {}), minutes)
        if code != 0:
            print(f"[lab gpu] setup failed (exit {code})", file=sys.stderr)
            return code
        commit = git(root, "rev-parse", "HEAD")
        started = time.time()
        out = root / "local" / "runs" / f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime(started))}-{name}-{(commit or 'nogit')[:7]}"
        try:
            code = labvm.ssh(vm, record, f"cd {vm.remote_dir} && timeout --signal=TERM --kill-after=60 {minutes}m "
                                         f"bash -lc {shlex.quote(job['run'])}", check=False,
                             timeout_s=minutes * 60 + 300).returncode
        except subprocess.TimeoutExpired:
            code = 124
        kept_disk = code == 255 and labvm._lost(vm)
        if kept_disk:
            print(f"[lab gpu] {vm.name} stopped under the job (preempted?); its disk is kept: `lab gpu {name}` runs it "
                  "again, `lab vm stop` deletes it", file=sys.stderr)
        elif job.get("fetch"):
            labvm.fetch(vm, record, job["fetch"], out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps({
            "repo": cfg["name"], "job": name, "run": job["run"], "commit": commit,
            "dirty": bool(git(root, "status", "--porcelain")), "vm": vm.name, "vm_type": vm.provider.type, "spot": spot,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "seconds": round(time.time() - started), "exit": code}, indent=2) + "\n")
        print(f"[lab gpu] exit {code}; {out}", file=sys.stderr)
        return code
    finally:
        if kept_disk:
            labvm.stop(vm, keep_disk=True)
        elif not keep:
            labvm.stop(vm)
            print(f"[lab gpu] {vm.name} deleted (billing ended)", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab gpu", description=__doc__.split("\n")[0])
    ap.add_argument("job", nargs="?")
    ap.add_argument("--keep", action="store_true", help="leave the VM running for the next job (it stays billed)")
    args = ap.parse_args(argv)
    root = Path.cwd()
    if not (root / FILE).exists():
        raise SystemExit(f"lab gpu: no {FILE} in {root}")
    cfg = tomllib.loads((root / FILE).read_text())
    cfg.setdefault("name", root.name)
    jobs = cfg.get("jobs", {})
    if args.job is None:
        print("\n".join(jobs))
        return 0
    if args.job not in jobs:
        raise SystemExit(f"lab gpu: no job {args.job!r} in {FILE}; jobs: {', '.join(jobs)}")
    # the environment names the VM for this process and for the watchdog it spawns
    os.environ.update({"LAB_VM": f"lab-{cfg['name']}", "LAB_VM_DIR": f"~/{cfg['name']}"})
    if "type" in cfg.get("vm", {}):
        os.environ["LAB_VM_TYPE"] = cfg["vm"]["type"]
    try:
        return run(root, cfg, args.job, args.keep)
    except ProviderError as e:
        raise SystemExit(f"lab gpu: {e}")


if __name__ == "__main__":
    raise SystemExit(main())
