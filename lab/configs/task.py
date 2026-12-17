"""A config search's task: the shared goal (lab/goal.py), the space and the config served today.

Beside [goal], a task TOML has [configs] space, base, cost_weight and optional values ({knob: [values]}), image (the
engine version served today, else the space's), fixed (flags served as they are, never searched) and deploy (flags the
search's launch sets itself, kept only in the exported command).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from lab.configs import space as S
from lab.goal import Goal


@dataclass(frozen=True)
class Task:
    path: Path
    goal: Goal
    space: S.Space              # with the task's own knob values
    base: S.Config              # the config served today
    cost_weight: float          # the gain in % one GPU-hour of trial must be worth (the score's lambda)
    image: str | None = None        # the engine image served today; None: the space's
    fixed: tuple[str, ...] = ()     # the serve command's flags outside the space, passed as they are
    deploy: tuple[str, ...] = ()    # their flags the search's launch sets itself (host, port...): export keeps them

    @classmethod
    def parse(cls, path: str | Path, root: Path) -> "Task":
        """The task at `path`; its paths are relative to `root`."""
        path = Path(path)
        raw = tomllib.loads(path.read_text())
        c = raw["configs"]
        space = S.load(root / c["space"]).with_values(c.get("values") or {})
        return cls(path, Goal.parse(raw, path, root), space, space.normalize(c.get("base") or {}),
                   float(c.get("cost_weight", 1.0)), c.get("image"), tuple(c.get("fixed") or ()),
                   tuple(c.get("deploy") or ()))
