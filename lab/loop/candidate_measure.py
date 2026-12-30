"""One candidate measured: served, checked and measured on the goal by the shared evaluator, then profiled, as worker
jobs."""
from __future__ import annotations

import time
from pathlib import Path

from evals.targets import target_spec
from lab.infra.context import ceiling_context, layers
from lab.loop.types import Calibration, Candidate, Measurement
from whetstone.records import ledger

PROFILE_TIMEOUT_S = 900


def evaluate(wk, tree: Path, task: str, base_score: float | None, out: Path) -> dict:
    """The worker's `evaluate` job: `tree` served jailed, checked and measured on `task`'s goal."""
    out.mkdir(parents=True, exist_ok=True)
    return wk.call("evaluate", {"tree": tree}, {"task": task, "base_score": base_score, "jailed": True,
                                                "workbench": None}, out)


def profile(wk, tree: Path, out: Path, t: target_spec.Target, root: Path) -> dict:
    """The worker's `profile` job at its defaults: {bundle, layers, kernels}, or {error}."""
    from lab.agent_tools.tools import _drop_links
    out.mkdir(parents=True, exist_ok=True)
    try:
        r = wk.call("profile", {"tree": tree}, {"kind": "profile", "args": {}, "workbench": None,
                                                "timeout_s": PROFILE_TIMEOUT_S}, out)
    except Exception as e:                       # noqa: BLE001  a measurement stands without its profile
        return {"error": f"{type(e).__name__}: {e}"}
    files = out / "files"
    if r.get("refused") or r.get("returncode") or not (files / "meta.json").exists():
        return {"error": r.get("refused") or str(r.get("output") or "the profile wrote no bundle")[-2000:]}
    _drop_links(files)
    blob = ledger.put_blob(files, root)
    return {"bundle": blob, "layers": layers.from_bundle(root / blob, t, r.get("gpu")),
            "kernels": ceiling_context.calibrate_kernels(root / blob, r.get("gpu"))}


def measured(r: dict, prof: dict, seconds: float) -> Measurement:
    """The Measurement of one `evaluate` reply and its profile."""
    return Measurement(r["passed"], r["gates"], r.get("value"), r.get("regime") or {}, prof, r.get("gpu"), seconds)


def measure(c: Candidate, cal: Calibration, t: target_spec.Target, wk, work: Path,
            root: Path = ledger.ROOT) -> Measurement:
    """`c` checked and measured on the goal; profiled when it passes."""
    t0 = time.monotonic()
    r = evaluate(wk, c.tree, cal.task, cal.baseline.score, work / "evaluate")
    prof = profile(wk, c.tree, work / "profile", t, root) if r["passed"] else {}
    return measured(r, prof, time.monotonic() - t0)
