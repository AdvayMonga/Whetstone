"""The model's part: the branches and their ceilings once, then each turn one change to one group of a branch's best."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Callable

from lab.configs.space import DEFAULT, Config, Space
from lab.configs.tree import Tree

Ask = Callable[[str, str], tuple[str, float]]     # (system, user) -> (text, usd)

SYSTEM = """You tune an inference engine's serving config for one workload, with no change to its code. The objective \
is measured under the latency limits; every candidate must pass the correctness gates. Branch groups (\"branch\": true) \
are big choices: each value is its own branch, tuned on its own before branches are compared. Other groups are tuned \
within a branch, one group a turn. A ceiling is the most a branch could gain in % against the baseline once tuned; \
derive it from the measurements and the group's hint, and say how. A knob whose values are "any" is one of the \
engine's own flags: its help says what it takes; give true or false for a flag that has a --no- form, any other value as a string. Reply with one JSON object and nothing else."""

OPEN = """Propose the branches worth trying, and the ceiling of the baseline's own branch. Reply:
{"main": {"ceiling_pct": N, "reason": "..."},
 "branches": [{"set": {"<branch-group knob>": value, ...}, "ceiling_pct": N, "reason": "..."}, ...]}"""

NEXT = """Propose the next candidate on branch `branch`: a change to one non-branch group of its best config. First \
reflect on what its last trials showed against what was expected. Revise its ceiling if the evidence moved it. Reply:
{"reflect": "...", "set": {"<knob>": value, ...}, "hypothesis": "...", "expect_pct": N,
 "ceiling_pct": N or null, "reason": "why the ceiling moved, or empty"}
`expect_pct` is the gain over the branch's best you expect, in %. A knob set to "default" is left to the engine."""


class ProposalError(ValueError):
    pass


@dataclass(frozen=True)
class Opened:
    main: tuple[float, str]                         # (ceiling_pct, reason) of the baseline's branch
    branches: tuple[tuple[Config, float, str], ...]  # (seed, ceiling_pct, reason)


@dataclass(frozen=True)
class Proposal:
    settings: Config
    group: str
    hypothesis: str
    expect_pct: float
    reflect: str
    ceiling: tuple[float, str] | None               # a revised (ceiling_pct, reason)


def reply(text: str) -> dict:
    """The JSON object in a reply."""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        raise ProposalError(f"no JSON object in the reply: {text[:500]!r}")
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError as e:
        raise ProposalError(f"the reply is not JSON: {e}") from None


def described(space: Space) -> dict:
    return {"groups": {g.name: {"branch": g.branch, "hint": g.hint} for g in space.groups.values()},
            "knobs": {k.name: {"group": k.group, "kind": k.kind,
                               "values": [DEFAULT, *k.values] if k.values or k.kind == "model" else "any",
                               **({"help": k.help} if k.help else {})}
                      for k in space.knobs.values()}}


def history(tree: Tree) -> dict:
    """The numbers and the engine's own errors: the API refused requests carrying the earlier replies' reasons and
    hypotheses."""
    return {"branches": [{"branch": dict(b.key), "ceiling_pct": b.ceiling_pct,
                          "best_turn": getattr(tree.best(b.key), "turn", None)}
                         for b in tree.branches.values()],
            "trials": [{k: v for k, v in asdict(n).items() if k not in ("branch", "hypothesis")}
                       | {"branch": dict(n.branch)} for n in tree.nodes]}


class Proposer:
    def __init__(self, ask: Ask, space: Space, context: dict):
        """`context`: the model, this host's GPUs, objective and limits, given with every request."""
        self.ask, self.space, self.context = ask, space, context
        self.usd = 0.0

    def _ask(self, instruction: str, facts: dict) -> dict:
        text, usd = self.ask(SYSTEM, json.dumps({**self.context, "space": described(self.space), **facts},
                                                indent=1, default=str) + "\n\n" + instruction)
        self.usd += usd
        return reply(text)

    def open(self, base: Config, engine: dict) -> Opened:
        """The branches off `base`, with their seeds checked against the space; `engine`: the baseline's metrics."""
        r = self._ask(OPEN, {"baseline": {"settings": base, "engine": engine}})
        try:
            main = (float(r["main"]["ceiling_pct"]), str(r["main"]["reason"]))
            out = []
            for b in r.get("branches") or []:
                if not b.get("set") or any(not self.space.groups[self.space.knobs[k].group].branch
                                           for k in b["set"] if k in self.space.knobs):
                    raise ProposalError(f"a branch sets only branch-group knobs: {b.get('set')}")
                out.append((self.space.normalize({**base, **b["set"]}), float(b["ceiling_pct"]), str(b["reason"])))
        except (KeyError, TypeError, ValueError) as e:
            raise ProposalError(f"the branches reply is malformed: {e}") from None
        return Opened(main, tuple(out))

    def next(self, tree: Tree, key: tuple, best: Config, engine: dict) -> Proposal:
        """One change to one non-branch group of `best`, the best config on branch `key`; never one already measured."""
        r = self._ask(NEXT, {"branch": dict(key), "best": {"settings": best, "engine": engine}, **history(tree)})
        try:
            child = self.space.normalize({**best, **r["set"]})
            groups = self.space.changed(best, child)
            if len(groups) != 1 or self.space.groups[next(iter(groups))].branch:
                raise ProposalError(f"a candidate changes one non-branch group; this changes {sorted(groups) or 'none'}")
            if tree.measured(child):
                raise ProposalError(f"{child} was already measured")
            c = r.get("ceiling_pct")
            return Proposal(child, groups.pop(), str(r.get("hypothesis", "")), float(r["expect_pct"]),
                            str(r.get("reflect", "")), None if c is None else (float(c), str(r.get("reason", ""))))
        except (KeyError, TypeError) as e:
            raise ProposalError(f"the candidate reply is malformed: {e}") from None
