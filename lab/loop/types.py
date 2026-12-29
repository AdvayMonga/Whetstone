"""What the parts of a run pass to each other."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lab.goal import Goal
from lab.infra.context.peaks import Peaks


@dataclass(frozen=True)
class Candidate:
    tree: Path                  # the engine tree to serve
    patch: str = ""             # its diff from the tree it was made from
    note: str = ""              # the change in one line


@dataclass(frozen=True)
class Measurement:
    correct: bool                                     # the checks passed (lab/engine_evaluator.py)
    gates: dict                                       # the checks' verdicts
    value: float | None = None                        # the goal's value; None when a check failed or no load held
    regime: dict = field(default_factory=dict)        # the regime's headline, validity and summary
    profile: dict = field(default_factory=dict)       # bundle (ledger blob), layers, kernels; or error
    gpu: dict | None = None
    seconds: float = 0.0

    @property
    def score(self) -> float | None:
        """The customer's benchmark score, when the goal has one."""
        return (self.gates.get("benchmark") or {}).get("score")


@dataclass(frozen=True)
class Calibration:
    task: str                   # the task TOML, relative to this repo, the worker reads the goal from
    goal: Goal
    peaks: Peaks
    commit: str                 # the engine commit measured
    baseline: Measurement


@dataclass(frozen=True)
class Gap:
    layer: str                          # kernels | model_execution | runtime | serving
    pct_of_time: float                  # its share of the profiled window
    pct_of_roofline: float | None       # 100 = at its ceiling; None where the layer has none
    recoverable_pct: float              # % of the window gone at its ceiling; its whole share without one


@dataclass(frozen=True)
class Pushed:
    branch: str                 # the win's branch on the engine repo
    url: str                    # its pull request
    patch: str                  # the patch as a ledger blob
