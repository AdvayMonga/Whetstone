"""One config on this GPU host: served, judged by the gates, measured on the task's regime, its engine metrics read."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from evals.targets import target
from lab.configs.space import Config
from lab.configs.task import Task
from lab.goal import Benchmark

POLL_S = 2.0
KL_CONCURRENCY = 32
TOL = 0.03                  # a load search resolves to 3 %
SAMPLE = re.compile(r"^([A-Za-z_:][\w:]*)(\{[^}]*\})?\s+(\S+)")


class ServeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Measured:
    result: dict                # the regime's result (evals/loadgen/measure.py)
    engine: dict                # {metric: value}: counters' change and gauges' last value over the measurement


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


class Bench:
    """Serves configs of `task` for the model, limits and correctness reference of target `t`."""

    def __init__(self, task: Task, t: target.Target):
        self.task, self.t, self.space = task, t, task.space

    @contextmanager
    def serve(self, config: Config, work: Path, port: int = 8100):
        """The engine serving `config` until the block ends; yields its URL. Raises ServeError if it never serves."""
        from evals.baselines.run import gpu_free
        work.mkdir(parents=True, exist_ok=True)
        if not gpu_free():
            raise RuntimeError("the GPU is still held by another process")
        cmd = self.space.command(config, self.t.model, port, self.t.max_model_len, self.task.image, self.task.fixed)
        (work / "launch.sh").write_text(cmd + "\n")
        url = f"http://127.0.0.1:{port}"
        with open(work / "serve.log", "a") as log:
            proc = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    env={**os.environ, **self.space.env(config)})
        try:
            t0 = time.monotonic()
            while True:
                if proc.poll() is not None:
                    raise ServeError(f"the engine exited with {proc.returncode}: {_tail(work / 'serve.log')}")
                if time.monotonic() - t0 > self.space.startup_timeout_s:
                    raise ServeError(f"the engine did not serve within {self.space.startup_timeout_s:.0f} s")
                try:
                    if get(url + self.space.health)[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(POLL_S)
            self.ready_s = time.monotonic() - t0        # launch to serving
            yield url
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
            if self.space.stop:
                subprocess.run(self.space.stop, shell=True, capture_output=True)
            gpu_free()

    def gate(self, url: str, base_score: float | None, work: Path) -> dict:
        """{passed, kl, benchmark}: the KL gate against the reference (and its tasks' answers correct), and the
        benchmark's score against the baseline's
        (`base_score` None: the baseline's own run, which passes by its score)."""
        from lab.gate.correctness import client, run
        from lab.gate.correctness.gate import Thresholds
        t = self.t
        kl = run.candidate(t.reference_dir, url, t.model, work / "kl.json", run.HFEncoder(t.model, t.chat_kwargs),
                           Thresholds(max_kl=t.max_kl, min_length_ratio=t.min_length_ratio), KL_CONCURRENCY,
                           api=client.Api(self.space.api, t.chat_kwargs))
        out = {"kl": {"verdict": kl["verdict"], "reasons": kl.get("reasons") or [],
                      "accuracy": ((kl.get("metrics") or {}).get("accuracy") or {}).get("tasks") or {}},
               "benchmark": None}
        passed = kl["verdict"] == "pass"
        b = self.task.goal.benchmark
        if b is not None:
            s = benchmark_score(b, url, t.model, work / "benchmark.log")
            ok = base_score is None or s >= base_score - b.max_drop
            out["benchmark"] = {"score": s, "base": base_score, "max_drop": b.max_drop, "passed": ok}
            passed = passed and ok
        return {"passed": passed, **out}

    def measure(self, url: str) -> Measured:
        """The task's regime against `url`, and the engine's metrics over it."""
        from evals.loadgen import measure
        from evals.regimes import REGIMES
        from lab.evaltools import BENCH_TIER
        name, sp = self.task.goal.regime, self.space
        tr = self.task.goal.traffic
        ctx = measure.Ctx.from_target(self.t, url, tier=BENCH_TIER, seed=0, tol=TOL,
                                      **({"workload": str(tr / "requests.jsonl"), "arrivals": str(tr / "arrivals.json")}
                                         if tr else {}))
        before = parse_metrics(get(url + sp.metrics)[1], sp.metrics_prefix)
        result = REGIMES[name](ctx)
        after = parse_metrics(get(url + sp.metrics)[1], sp.metrics_prefix)
        return Measured(result, engine_change(before, after))


def _tail(path: Path, n: int = 2000) -> str:
    return path.read_text()[-n:] if path.exists() else ""
