"""The premise check: is one static config of an engine best in every phase, or does each phase have its own?"""
from __future__ import annotations

from pathlib import Path
from statistics import fmean, median

from evals.baselines import autotune

from . import plasticity_arm_run, schedule, plasticity_score


def run(cfg_path: str | Path, arm: str, out: Path, phase_s: float, seed: int) -> None:
    """Each config of vLLM's auto_tune grid on each phase alone, at rate 1; a run with a manifest is not repeated."""
    phases = schedule.order(schedule.load(cfg_path), False, 0)
    for c in autotune.configs({}):
        args = " ".join(f"--{flag} {v}" for flag, v in c.items())
        for p in phases:
            d = out / "-".join(str(v) for v in c.values()) / f"steady-{p}"
            if not (d / "manifest.json").exists():
                m = plasticity_arm_run.run(cfg_path, arm, d, phase_s, seed, only=p, args=args)
                print(f"{args} {p}: {m['requests']} requests, client lag p99 {m['headroom'].get('lag_p99_ms')} ms", flush=True)


def table(runs: list[dict], k: float = 2.0) -> tuple[str, str]:
    """Per phase: the best config against the one config best over all phases (equal weight); returns the table and
    that config. Attainment is under limits of k x the fastest config's median, past each run's lead-in."""
    runs = [{**r, "rows": [x for x in r["rows"] if x["sched_s"] >= r["config"]["score"]["lead_in_s"]]}
            for r in runs if r["mode"] == "steady"]
    lim, att, ttft = plasticity_score.limits(runs, k), {}, {}
    for r in runs:
        att[r["arm"], r["only"]] = plasticity_score.attainment(r, lim)[r["only"]] or 0.0
        ok = [plasticity_score.measures(x)["ttft"] for x in r["rows"] if x["outcome"] == "ok"]
        ttft[r["arm"], r["only"]] = median(ok) if ok else float("inf")
    arms, phases = sorted({a for a, _ in att}), list(dict.fromkeys(p for _, p in att))
    rank = lambda a, p: (att[a, p], -ttft[a, p])              # attainment, then the lower median TTFT
    one = max(arms, key=lambda a: (fmean(att[a, p] for p in phases), -fmean(ttft[a, p] for p in phases)))
    rows = [f"| phase | best config | its attainment | its TTFT p50 ms | one config ({one}) | its TTFT p50 ms | gap |",
            "|---|---|---|---|---|---|---|"]
    for p in phases:
        best = max(arms, key=lambda a: rank(a, p))
        rows.append(f"| {p} | {best} | {att[best, p]:.1%} | {ttft[best, p] * 1e3:.0f} | {att[one, p]:.1%} | "
                    f"{ttft[one, p] * 1e3:.0f} | {att[best, p] - att[one, p]:.1%} |")
    return "\n".join(rows), one
