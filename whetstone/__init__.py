"""GPU runs from Python, on the path `whetstone gpu` takes (whetstone/gpu/gpu_job.py).

    import whetstone
    r = whetstone.run("python bench.py --out out", fetch="out")    # r.exit, r.out, r.manifest
    whetstone.job("bench")                                          # a job of the repo's whetstone.toml
    whetstone.stop()                                                # after keep=True
    whetstone.job("bench", detach=True)                             # returns at once; r.exit is None until collected
    whetstone.collect()                                             # the ended detached runs, as Results
    whetstone.vms()                                                 # every whetstone VM in the cloud project
    whetstone.stop(all=True)                                        # the repo's VM and its own-VM runs'
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from whetstone.gpu.providers import ProviderError as Error  # noqa: F401  (the cloud or the VM refused)


@dataclass(frozen=True)
class Result:
    exit: int | None         # the command's exit code; the setup's when that failed; None: detached, not collected
    out: Path | None         # local/runs/<time>-<label>-<commit>/: what was fetched, and manifest.json
    manifest: dict | None


def _run(root: Path, cfg: dict, label: str, spec: dict, keep: bool, own_vm: bool, detach: bool) -> Result:
    from whetstone.gpu import gpu_job as _job        # here: `whetstone gpu` runs that module as __main__
    _job.secrets(root, cfg.get("secrets", []))
    try:
        out = _job.detach(root, cfg, label, spec, own_vm) if detach else _job.run(root, cfg, label, spec, keep, own_vm)[1]
    except _job.Failed as e:
        return Result(e.args[0], None, None)
    manifest = json.loads((out / "manifest.json").read_text())
    return Result(manifest["exit"], out, manifest)


def run(command: str, *, repo: str | Path = ".", fetch: str | None = None, sandbox: bool = False, keep: bool = False,
        own_vm: bool = False, detach: bool = False, label: str = "run", name: str | None = None, vm_type: str | None = None, hours: float | None = None,
        secrets: list[str] | None = None, setup: str | None = None, models: list[str] | None = None) -> Result:
    """`command` in `repo`'s tree on a GPU VM, `fetch` brought back; the VM is deleted unless `keep`. `own_vm`: on a
    VM of its own, so calls from several threads run at once. `detach`: started and left to run; `collect` later. The
    repo's whetstone.toml, when it has one, supplies
    what the arguments leave out."""
    from whetstone.gpu import gpu_job as _job
    root = Path(repo).resolve()
    cfg = _job.load(root)
    cfg.update({k: v for k, v in (("name", name), ("secrets", secrets)) if v is not None})
    cfg["vm"] = {**cfg.get("vm", {}), **{k: v for k, v in (("type", vm_type), ("max_hours", hours)) if v is not None}}
    cfg["setup"] = {**cfg.get("setup", {}), **{k: v for k, v in (("script", setup), ("models", models)) if v is not None}}
    return _run(root, cfg, label, {"run": command, "fetch": fetch, "sandbox": sandbox}, keep, own_vm, detach)


def job(name: str, *, repo: str | Path = ".", keep: bool = False, own_vm: bool = False, detach: bool = False) -> Result:
    """The job `name` of `repo`'s whetstone.toml."""
    from whetstone.gpu import gpu_job as _job
    root = Path(repo).resolve()
    cfg = _job.load(root)
    return _run(root, cfg, name, cfg["jobs"][name], keep, own_vm, detach)


def collect(*, repo: str | Path = ".") -> list[Result]:
    """The repo's detached runs that have ended: results fetched, manifests completed, VMs deleted."""
    from whetstone.gpu import gpu_job as _job
    root = Path(repo).resolve()
    cfg = _job.load(root)
    waiting = [out for out, _ in _job.pending(root, cfg)]
    _job.collect(root, cfg)
    done = [(out, json.loads((out / "manifest.json").read_text())) for out in waiting]
    return [Result(m["exit"], out, m) for out, m in done if m["exit"] is not None]


def stop(*, repo: str | Path = ".", name: str | None = None, all: bool = False) -> list[str]:
    """Delete the repo's VM, and with `all` its own-VM runs' too: billing ends. The names deleted."""
    from whetstone.gpu import gpu_job as _job, vm as _vm
    cfg = _job.load(Path(repo).resolve())
    vm = _job.machine({**cfg, **({"name": name} if name else {})})
    names = [r.name for r in _job.fleet(vm)] if all else [vm.name]
    for n in names:
        _job.again("delete", _vm.stop, dataclasses.replace(vm, name=n))
    return names


def vms() -> list[dict]:
    """Every whetstone VM in the cloud project: {name, state, type, spot, minutes_left (of VMs armed from this machine)}."""
    from whetstone.gpu import gpu_job as _job, vm as _vm
    vm = _job.machine({"name": "x"})
    return [{"name": r.name, "state": r.state, "type": r.type, "spot": r.spot,
             "minutes_left": round(_vm.left_s(dataclasses.replace(vm, name=r.name)) / 60)}
            for r in vm.provider.all() if r.name.startswith("whetstone-")]
