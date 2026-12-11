"""Which branch gets the next turn: score = best + (ceiling - best) * confidence - cost_weight * trial hours.

All in % gain against the baseline: the gain a branch can still reach, wherever the run is; confidence is
1 / (1 + trials that fell short of their expected gain).
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from lab.configs.tree import Tree


@dataclass(frozen=True)
class Score:
    best_pct: float
    room_pct: float
    confidence: float
    hours: float
    score: float


def score(tree: Tree, key: tuple, cost_weight: float, hours: float) -> Score:
    """Branch `key`'s score; `hours` is a trial's GPU-hours where the branch has none of its own."""
    best, own = tree.best(key), tree.trials(key)
    best_pct = best.gain_pct if best else 0.0
    room = 0.0 if own and best is None else max(0.0, tree.branches[key].ceiling_pct - best_pct)   # its seed failed
    conf = 1.0 / (1 + tree.misses(key))
    h = statistics.mean(n.hours for n in own) if own else hours
    return Score(best_pct, room, conf, h, best_pct + room * conf - cost_weight * h)


def pick(tree: Tree, cost_weight: float, hours: float) -> tuple[tuple, Score] | None:
    """The branch with the highest score and its score; None when no branch has room left below its ceiling."""
    scored = [(k, score(tree, k, cost_weight, hours)) for k in tree.branches]
    open_ = [(k, s) for k, s in scored if s.room_pct > 0]
    return max(open_, key=lambda ks: ks[1].score, default=None)
