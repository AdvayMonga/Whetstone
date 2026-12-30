"""What a run measures once before its turns: the reference answers, the baseline on the goal, its profile and the
GPU's peaks."""
from __future__ import annotations

import time
from pathlib import Path

from evals.targets import target_spec
from lab.goal import Goal
from lab.infra.context import peaks
from lab.loop import candidate_measure as M
from lab.loop.types import Calibration
from whetstone.records import ledger
from evals.targets import engine_paths


def calibrate(t: target_spec.Target, task: str, goal: Goal, wk, work: Path, root: Path = ledger.ROOT,
              peaks_dir: Path | None = None) -> Calibration:
    """HEAD checked, measured on the goal and profiled; raises when it fails a check, holds no load or the GPU has
    no peaks."""
    from lab.gate.correctness import hf
    from lab.infra.sandbox import grader
    t0 = time.monotonic()
    sha = engine_paths.commit(t.engine_repo)
    tree = work / "base"
    grader.export(t.engine_repo, sha, tree)
    if not target_spec.reference_complete(t.reference_dir):
        hf.build(t.reference_dir, t.tasks, wk)
    r = M.evaluate(wk, tree, task, None, work / "evaluate")
    if not r["passed"]:
        raise RuntimeError(f"HEAD fails the checks: {r['gates']}")
    if r["value"] is None:
        raise RuntimeError(f"HEAD holds no valid load: {r['regime'].get('invalid_reasons')}")
    gpu = r.get("gpu") or {}
    hw = peaks.load(gpu["name"], gpu.get("driver_version"), peaks_dir) if gpu.get("name") else None
    if hw is None:
        raise RuntimeError(f"no peaks for GPU {gpu.get('name')!r}: `lab peaks` measures them")
    prof = M.profile(wk, tree, work / "profile", t, root)
    return Calibration(task, goal, hw, sha, M.measured(r, prof, time.monotonic() - t0))
