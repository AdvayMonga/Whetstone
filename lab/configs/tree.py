"""The candidate tree: every config measured, linked to the one it changed, and the branches they are on."""
from __future__ import annotations

from dataclasses import dataclass, field

from lab.configs.space import Config


@dataclass(frozen=True)
class Node:
    turn: int
    parent: int | None
    branch: tuple
    settings: Config
    group: str | None               # the group changed from the parent; None for the baseline and a branch's seed
    passed: bool                    # every gate passed
    value: float | None             # the objective
    gain_pct: float | None          # against the baseline, positive is better; None when not measured or invalid
    hours: float                    # GPU-hours the trial took
    hypothesis: str = ""
    expect_pct: float | None = None  # the gain over the parent the proposer expected
    error: str = ""                 # why the engine did not serve it


@dataclass
class Branch:
    key: tuple
    seed: Config                    # the config its first trial measures
    ceiling_pct: float              # the most it is estimated to gain against the baseline
    reason: str
    history: list = field(default_factory=list)     # earlier (ceiling_pct, reason) pairs


class Tree:
    def __init__(self):
        self.nodes: list[Node] = []
        self.branches: dict[tuple, Branch] = {}

    def add(self, node: Node) -> None:
        self.nodes.append(node)

    def trials(self, key: tuple) -> list[Node]:
        return [n for n in self.nodes if n.branch == key]

    def best(self, key: tuple | None = None) -> Node | None:
        """The node with the highest gain, on branch `key` or on any."""
        done = [n for n in self.nodes if n.gain_pct is not None and (key is None or n.branch == key)]
        return max(done, key=lambda n: n.gain_pct, default=None)

    def measured(self, settings: Config) -> bool:
        return any(n.settings == settings for n in self.nodes)

    def misses(self, key: tuple, band_pct: float) -> int:
        """Trials on `key` that fell short of their expected gain by more than the noise band."""
        gain = {n.turn: n.gain_pct for n in self.nodes}
        return sum(1 for n in self.trials(key) if n.expect_pct is not None and n.gain_pct is not None
                   and gain.get(n.parent) is not None and n.expect_pct - (n.gain_pct - gain[n.parent]) > band_pct)

    def revise(self, key: tuple, ceiling_pct: float, reason: str) -> None:
        b = self.branches[key]
        b.history.append((b.ceiling_pct, b.reason))
        b.ceiling_pct, b.reason = ceiling_pct, reason
