"""GPU runs from Python, on the path `lab gpu` takes (lab/infra/cloud/job.py).

    import whetstone
    r = whetstone.run("python bench.py --out out", fetch="out")    # r.exit, r.out, r.manifest
    whetstone.job("bench")                                          # a job of the repo's whetstone.toml
    whetstone.stop()                                                # after keep=True
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from lab.infra.cloud import job as _job
from lab.infra.cloud import vm as _vm
from lab.infra.cloud.providers import ProviderError as Error  # noqa: F401  (the cloud or the VM refused)


@dataclass(frozen=True)
class Result:
    exit: int                # the command's exit code; the setup's when that failed
    out: Path | None         # local/runs/<time>-<label>-<commit>/: what was fetched, and manifest.json
    manifest: dict | None


def _run(root: Path, cfg: dict, label: str, spec: dict, keep: bool) -> Result:
    _job.select(cfg)
    _job.secrets(root, cfg.get("secrets", []))
    try:
        code, out = _job.run(root, cfg, label, spec, keep)
    except _job.Failed as e:
        return Result(e.args[0], None, None)
    return Result(code, out, json.loads((out / "manifest.json").read_text()))


def run(command: str, *, repo: str | Path = ".", fetch: str | None = None, sandbox: bool = False, keep: bool = False,
        label: str = "run", name: str | None = None, vm_type: str | None = None, hours: float | None = None,
        secrets: list[str] | None = None, setup: str | None = None, models: list[str] | None = None) -> Result:
    """`command` in `repo`'s tree on a GPU VM, `fetch` brought back; the VM is deleted unless `keep`. The repo's
    whetstone.toml, when it has one, supplies what the arguments leave out."""
    root = Path(repo).resolve()
    cfg = _job.load(root)
    cfg.update({k: v for k, v in (("name", name), ("secrets", secrets)) if v is not None})
    cfg["vm"] = {**cfg.get("vm", {}), **{k: v for k, v in (("type", vm_type), ("max_hours", hours)) if v is not None}}
    cfg["setup"] = {**cfg.get("setup", {}), **{k: v for k, v in (("script", setup), ("models", models)) if v is not None}}
    return _run(root, cfg, label, {"run": command, "fetch": fetch, "sandbox": sandbox}, keep)


def job(name: str, *, repo: str | Path = ".", keep: bool = False) -> Result:
    """The job `name` of `repo`'s whetstone.toml."""
    root = Path(repo).resolve()
    cfg = _job.load(root)
    return _run(root, cfg, name, cfg["jobs"][name], keep)


def stop(*, repo: str | Path = ".", name: str | None = None) -> None:
    """Delete the repo's VM: billing ends."""
    cfg = _job.load(Path(repo).resolve())
    _job.select({**cfg, **({"name": name} if name else {})})
    _vm.stop(_vm.VM())
