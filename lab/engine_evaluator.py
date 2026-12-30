"""One evaluator for every search: a served engine's answers checked against the reference, then measured on the goal.

Serving is the caller's (the config search's launch, the free search's sandboxed worker); the evaluator needs only
the engine's URL.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from evals.targets import target_spec
from lab.goal import Benchmark, Goal

KL_CONCURRENCY = 32
TOL = 0.03                  # a load search resolves to 3 %
SAMPLE = re.compile(r"^([A-Za-z_:][\w:]*)(\{[^}]*\})?\s+(\S+)")


@dataclass(frozen=True)
class Metrics:
    path: str                   # the engine's Prometheus page
    prefix: str                 # the engine's own metrics' name prefix


def get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode()


def parse_metrics(text: str, prefix: str) -> dict[str, tuple[str, float]]:
    """{name: (type, value)} of a Prometheus page's samples named `prefix`*, summed over labels; no buckets."""
    types, out = {}, {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(maxsplit=3)
            types[name] = kind
            continue
        m = SAMPLE.match(line)
        if not m or not m.group(1).startswith(prefix) or m.group(1).endswith("_bucket"):
            continue
        name = m.group(1)
        family = re.sub(r"_(total|sum|count)$", "", name)
        kind = "gauge" if types.get(name, types.get(family)) == "gauge" else "counter"
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        out[name] = (kind, out.get(name, (kind, 0.0))[1] + v)
    return out


def engine_change(before: dict, after: dict) -> dict[str, float]:
    """Each counter's change and each gauge's last value between two pages."""
    return {k: (v if kind == "gauge" else v - before.get(k, (kind, 0.0))[1]) for k, (kind, v) in sorted(after.items())}


def benchmark_score(b: Benchmark, url: str, model: str, out: Path) -> float:
    """The customer's benchmark run against `url`: the `score` key of the JSON object on its last stdout line."""
    r = subprocess.run(b.cmd.replace("{url}", url).replace("{model}", model), shell=True, capture_output=True, text=True,
                       timeout=b.timeout_s)
    out.write_text(r.stdout + r.stderr)
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    if r.returncode or not lines:
        raise RuntimeError(f"the benchmark exited {r.returncode}: {(r.stderr or r.stdout)[-1000:]}")
    return float(json.loads(lines[-1])[b.score])


class Evaluator:
    """Checks and measures an engine serving `goal` for target `t`'s model, limits and correctness reference; `api`:
    the engine's API dialect; `metrics`: its Prometheus page, read over each measurement when given."""

    def __init__(self, goal: Goal, t: target_spec.Target, api: str, metrics: Metrics | None = None):
        self.goal, self.t, self.api, self.metrics = goal, t, api, metrics

    def check(self, url: str, base_score: float | None, work: Path) -> dict:
        """{passed, kl, benchmark}: the KL check against the reference (and its tasks' answers correct), and the
        benchmark's score against the baseline's (`base_score` None: the baseline's own run, which passes by its score)."""
        from lab.gate.correctness import gate_client, gate_run
        from lab.gate.correctness.gate import Thresholds
        t = self.t
        work.mkdir(parents=True, exist_ok=True)
        kl = gate_run.candidate(t.reference_dir, url, t.model, work / "kl.json", gate_run.HFEncoder(t.model, t.chat_kwargs),
                           Thresholds(max_kl=t.max_kl, min_length_ratio=t.min_length_ratio), KL_CONCURRENCY,
                           api=gate_client.Api(self.api, t.chat_kwargs))
        out = {"kl": {"verdict": kl["verdict"], "reasons": kl.get("reasons") or [],
                      "accuracy": ((kl.get("metrics") or {}).get("accuracy") or {}).get("tasks") or {}},
               "benchmark": None}
        passed = kl["verdict"] == "pass"
        b = self.goal.benchmark
        if b is not None:
            s = benchmark_score(b, url, t.model, work / "benchmark.log")
            ok = base_score is None or s >= base_score - b.max_drop
            out["benchmark"] = {"score": s, "base": base_score, "max_drop": b.max_drop, "passed": ok}
            passed = passed and ok
        return {"passed": passed, **out}

    def measure(self, url: str) -> tuple[dict, dict]:
        """The goal's regime against `url`, and the engine's metrics over it ({} without `metrics`)."""
        from evals.loadgen import regime_measure
        from evals.regimes import REGIMES
        from lab.agent_tools.evaltools import BENCH_TIER
        tr = self.goal.traffic
        ctx = regime_measure.Ctx.from_target(self.t, url, tier=BENCH_TIER, seed=0, tol=TOL,
                                      **({"workload": str(tr / "requests.jsonl"), "arrivals": str(tr / "arrivals.json")}
                                         if tr else {}))
        m = self.metrics
        before = parse_metrics(get(url + m.path)[1], m.prefix) if m else {}
        result = REGIMES[self.goal.regime](ctx)
        after = parse_metrics(get(url + m.path)[1], m.prefix) if m else {}
        return result, engine_change(before, after)

    def evaluate(self, url: str, gpus: int, base_score: float | None, work: Path) -> dict:
        """{passed, gates, value, regime, engine, check_s, measure_s}: checked, then measured when the checks pass;
        `value` is the goal's on `gpus` GPUs, None when no load was valid."""
        t0 = time.monotonic()
        gates = self.check(url, base_score, work / "gate")
        t1 = time.monotonic()
        if not gates["passed"]:
            return {"passed": False, "gates": gates, "value": None, "check_s": t1 - t0}
        result, eng = self.measure(url)
        return {"passed": True, "gates": gates, "value": self.goal.value(result, gpus),
                "check_s": t1 - t0, "measure_s": time.monotonic() - t1,
                "regime": {k: result.get(k) for k in ("value", "valid", "invalid_reasons", "summary", "curve")}, "engine": eng}
