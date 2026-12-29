"""What a run improves, the same for every search: one regime scored as cost or goodput, the target, and the gates.

A task TOML's [goal] has regime, metric (goodput | cost | curve, the last saturated only), gpu_usd_per_hour (cost only) and an optional target (its
target spec, else LAB_TARGET); an optional [benchmark] cmd, score, max_drop and timeout_s is a gate beyond the KL
check, and an optional [traffic] dir is a customer's own workload from `lab traffic import`, replayed in place of the
corpus. An optional [goal] stop_at_pct ends a run once its best gains that much against the baseline. Each search
reads its own section beside these.
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

METRICS = ("goodput", "cost", "curve")
LOWER_IS_BETTER = ("single_stream", "cold_start")      # regimes whose headline is a latency
TRAFFIC_FILES = ("requests.jsonl", "arrivals.json")     # what `lab traffic import` writes


@dataclass(frozen=True)
class Benchmark:
    cmd: str                    # shell command with {url} and {model}; its last stdout line is a JSON object
    score: str                  # the key of the score in that object; higher is better
    max_drop: float             # how far below the baseline's score a candidate may land
    timeout_s: float = 3600.0


@dataclass(frozen=True)
class Goal:
    regime: str
    metric: str                     # goodput: the regime's headline per GPU | cost: $ per million output tokens |
                                    # curve: geomean of saturated output tok/s per GPU at each speed-per-user target
    gpu_usd_per_hour: float = 0.0   # the customer's price of one GPU-hour
    target: Path | None = None      # the target spec; None: LAB_TARGET
    benchmark: Benchmark | None = None
    traffic: Path | None = None     # a `lab traffic import` dir: requests.jsonl and arrivals.json
    stop_at_pct: float | None = None    # a run stops once its best gains this much against the baseline

    @property
    def better(self) -> str:
        return "lower" if self.metric == "cost" or self.regime in LOWER_IS_BETTER else "higher"

    @property
    def unit(self) -> str:
        if self.metric == "curve":
            from evals.regimes.saturated import TARGETS
            return f"output tok/s per GPU, geomean at {' and '.join(f'{s:.0f}' for s in TARGETS)} tok/s per user"
        return f"{self.regime} goodput per GPU" if self.metric == "goodput" else "$ per M output tokens"

    def value(self, result: dict, gpus: int) -> float | None:
        """The goal's value of one regime result served on `gpus` GPUs; None when it is invalid or met no load."""
        if self.metric == "curve":
            from evals.regimes import saturated
            ts = list(saturated.score(result.get("curve") or [], gpus).values()) if result.get("valid") else [None]
            return math.prod(ts) ** (1 / len(ts)) if all(ts) else None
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

    def record(self) -> dict:
        """What a run's records keep of the goal."""
        return {"metric": self.metric, "regime": self.regime, "gpu_usd_per_hour": self.gpu_usd_per_hour}

    @classmethod
    def load(cls, path: Path, root: Path) -> "Goal":
        """The goal of the task TOML at `path`."""
        return cls.parse(tomllib.loads(Path(path).read_text()), Path(path), root)

    @classmethod
    def parse(cls, raw: dict, path: Path, root: Path) -> "Goal":
        """The goal of task TOML `raw` (read from `path`); its paths are relative to `root`."""
        from evals.regimes import REGIMES
        g = raw["goal"]
        if g["metric"] not in METRICS:
            raise ValueError(f"{path}: metric {g['metric']!r} is not one of {METRICS}")
        if g["regime"] not in REGIMES:
            raise ValueError(f"{path}: regime {g['regime']!r} is not one of {list(REGIMES)}")
        if g["metric"] == "curve" and g["regime"] != "saturated":
            raise ValueError(f"{path}: a curve metric needs the saturated regime")
        if g["metric"] == "cost" and not g.get("gpu_usd_per_hour"):
            raise ValueError(f"{path}: a cost metric needs gpu_usd_per_hour")
        b = raw.get("benchmark")
        return cls(g["regime"], g["metric"], float(g.get("gpu_usd_per_hour") or 0.0),
                   root / g["target"] if g.get("target") else None,
                   Benchmark(b["cmd"], b["score"], float(b["max_drop"]), float(b.get("timeout_s", 3600))) if b else None,
                   root / raw["traffic"]["dir"] if raw.get("traffic") else None,
                   float(g["stop_at_pct"]) if "stop_at_pct" in g else None)
