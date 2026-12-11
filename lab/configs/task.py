"""A config search's task: the space, the config served today, the objective on one regime, and the gates.

A task TOML has [search] space, base, objective (goodput | cost), regime, gpu_usd_per_hour (cost only), cost_weight
and optional values ({knob: [values]}), target (its target spec, else LAB_TARGET), image (the engine version served
today, else the space's), fixed (flags served as they are, never searched) and deploy (flags the search's launch sets
itself, kept only in the exported command), an optional [benchmark] cmd, score, max_drop and timeout_s, and an optional
[traffic] dir: a customer's own workload from `lab traffic import`, replayed in place of the corpus.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from lab.configs import space as S

# The regimes a config is scored on: a load the latency limits hold at (sustained: closed loop, a config search's
# own), or offline's flat-out output tokens/s.
REGIMES = ("realistic", "shared_prefix_multi_turn", "long_prompt_short_output", "short_prompt_long_output",
           "saturated", "bursty", "offline", "sustained")
METRICS = ("goodput", "cost")
TRAFFIC_FILES = ("requests.jsonl", "arrivals.json")     # what `lab traffic import` writes


@dataclass(frozen=True)
class Objective:
    metric: str                 # goodput: the regime's headline per GPU | cost: $ per million output tokens
    regime: str
    gpu_usd_per_hour: float     # the customer's price of one GPU-hour

    @property
    def better(self) -> str:
        return "higher" if self.metric == "goodput" else "lower"

    @property
    def unit(self) -> str:
        return f"{self.regime} goodput per GPU" if self.metric == "goodput" else "$ per M output tokens"

    def value(self, result: dict, gpus: int) -> float | None:
        """The objective of one regime result served on `gpus` GPUs; None when it is invalid or met no load."""
        if not result.get("valid") or not result.get("value"):
            return None
        if self.metric == "goodput":
            return result["value"] / gpus
        tps = (result.get("summary") or {}).get("output_tok_per_s")
        return self.gpu_usd_per_hour * gpus / (tps * 3600) * 1e6 if tps else None

    def gain_pct(self, base: float, new: float | None) -> float | None:
        """How much better `new` is than `base`, in percent; positive is better."""
        if new is None:
            return None
        d = (new - base) / base * 100
        return d if self.better == "higher" else -d


@dataclass(frozen=True)
class Benchmark:
    cmd: str                    # shell command with {url} and {model}; its last stdout line is a JSON object
    score: str                  # the key of the score in that object; higher is better
    max_drop: float             # how far below the baseline's score a candidate may land
    timeout_s: float = 3600.0


@dataclass(frozen=True)
class Task:
    path: Path
    space: S.Space              # with the task's own knob values
    base: S.Config              # the config served today
    objective: Objective
    cost_weight: float          # the gain in % one GPU-hour of trial must be worth (the score's lambda)
    benchmark: Benchmark | None
    traffic: Path | None = None     # a `lab traffic import` dir: requests.jsonl and arrivals.json
    target: Path | None = None      # the target spec the task is for; None: LAB_TARGET
    image: str | None = None        # the engine image served today; None: the space's
    fixed: tuple[str, ...] = ()     # the serve command's flags outside the space, passed as they are
    deploy: tuple[str, ...] = ()    # their flags the search's launch sets itself (host, port...): export keeps them

    @classmethod
    def parse(cls, path: str | Path, root: Path) -> "Task":
        """The task at `path`; its space is relative to `root`."""
        path = Path(path)
        raw = tomllib.loads(path.read_text())
        s = raw["search"]
        if s["objective"] not in METRICS:
            raise ValueError(f"{path}: objective {s['objective']!r} is not one of {METRICS}")
        if s["regime"] not in REGIMES:
            raise ValueError(f"{path}: regime {s['regime']!r} is not one of {REGIMES}")
        if s["objective"] == "cost" and not s.get("gpu_usd_per_hour"):
            raise ValueError(f"{path}: a cost objective needs gpu_usd_per_hour")
        space = S.load(root / s["space"]).with_values(s.get("values") or {})
        b = raw.get("benchmark")
        return cls(path, space, space.normalize(s.get("base") or {}),
                   Objective(s["objective"], s["regime"], float(s.get("gpu_usd_per_hour") or 0.0)),
                   float(s.get("cost_weight", 1.0)),
                   Benchmark(b["cmd"], b["score"], float(b["max_drop"]), float(b.get("timeout_s", 3600)))
                   if b else None,
                   root / raw["traffic"]["dir"] if raw.get("traffic") else None,
                   root / s["target"] if s.get("target") else None, s.get("image"), tuple(s.get("fixed") or ()),
                   tuple(s.get("deploy") or ()))
