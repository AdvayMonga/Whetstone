"""Scores from raw rows: derived limits, SLO attainment per phase, retention and adaptation time, over repeats."""
from __future__ import annotations

import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from os.path import commonprefix
from statistics import fmean, median

REF_RATE = 1.0          # limits come from the steady runs at this rate scale
RECOVERED = 0.9         # a window has adapted at this share of the arm's steady attainment


def load(root: str | Path) -> list[dict]:
    """Every run under `root`: its manifest with its rows; training runs are left out."""
    runs = []
    for m in sorted(Path(root).rglob("manifest.json")):
        run = json.loads(m.read_text())
        if run["mode"] != "train":
            with gzip.open(m.with_name("rows.jsonl.gz"), "rt") as f:
                runs.append({**run, "rows": [json.loads(x) for x in f]})
    return runs


def measures(r: dict) -> dict:
    """An ok row's latencies in seconds, from its scheduled time."""
    t, n = r["token_s"], r["out_tokens"]
    return {"ttft": t[0] - r["sched_s"], "tpot": (t[-1] - t[0]) / (n - 1) if n > 1 else None, "e2e": r["end_s"] - r["sched_s"]}


def _slo(run: dict) -> dict:
    """(phase, class) -> the measures its limits are on."""
    return {(s["phase"], s["class"]): s["slo"] for s in run["config"]["stream"]}


def limits(runs: list[dict], k: float) -> dict:
    """(phase, class, measure) -> k x the fastest arm's steady-state median."""
    per = defaultdict(list)
    for run in runs:
        if run["mode"] == "steady" and run["rate"] == REF_RATE:
            slo = _slo(run)
            for r in run["rows"]:
                if r["outcome"] == "ok":
                    m = measures(r)
                    for x in slo[r["phase"], r["class"]]:
                        if m[x] is not None:
                            per[r["phase"], r["class"], x, run["arm"]].append(m[x])
    best = defaultdict(list)
    for (*key, _arm), v in per.items():
        best[tuple(key)].append(median(v))
    return {key: k * min(v) for key, v in best.items()}


def met(r: dict, slo: dict, lim: dict) -> bool:
    """Whether a row met its phase's limits; a failed, shed or timed-out request did not."""
    if r["outcome"] != "ok":
        return False
    m = measures(r)
    return all(m[x] is None or m[x] <= lim[r["phase"], r["class"], x] for x in slo[r["phase"], r["class"]])


def attainment(run: dict, lim: dict) -> dict:
    """phase -> the share of the requests that arrived in it and met their limits."""
    slo, by = _slo(run), defaultdict(list)
    for r in run["rows"]:
        if r["phase"] != "trickle":
            by[r["phase"]].append(met(r, slo, lim))
    return {p["name"]: fmean(by[p["name"]]) if by[p["name"]] else None for p in run["phases"]}


def adaptation(run: dict, lim: dict, steady: dict, window_s: float) -> dict:
    """phase -> seconds after the shift into it until windowed attainment is back at its steady level and stays."""
    slo, out = _slo(run), {}
    for p in run["phases"][1:]:
        wins = defaultdict(list)
        for r in run["rows"]:
            if r["phase"] == p["name"]:
                wins[int((r["sched_s"] - p["start_s"]) // window_s)].append(met(r, slo, lim))
        bad = [w for w, v in wins.items() if fmean(v) < RECOVERED * steady[p["name"]]]
        out[p["name"]] = min((max(bad) + 1) * window_s, run["phase_s"]) if bad else 0.0
    return out


def answers(run: dict, alone: dict) -> dict:
    """phase -> (the share of its requests answered as in the arm's steady run of it, the median matching prefix in
    characters); `alone` maps a phase to that run's {request id: text}."""
    out = {}
    for p in run["phases"]:
        pairs = [(r["text"], alone[p["name"]][r["id"]]) for r in run["rows"]
                 if r["phase"] == p["name"] and r["outcome"] == "ok" and r["id"] in alone.get(p["name"], {})]
        out[p["name"]] = (fmean(a == b for a, b in pairs), median(len(commonprefix(x)) for x in pairs)) if pairs else (None, None)
    return out


def ci(xs: list[float]) -> list[float] | None:
    """Mean and a 95% bootstrap interval over repeats."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    rng = random.Random(0)
    means = sorted(fmean(rng.choices(xs, k=len(xs))) for _ in range(2000))
    return [round(v, 4) for v in (fmean(xs), means[49], means[1949])]


def score(runs: list[dict], k: float = 2.0, window_s: float = 10.0) -> dict:
    """Each arm's shifting runs scored against the limits and its own steady runs, per cell of the factors."""
    texts = {(r["arm"], r["only"], r["phase_s"], r["rate"], r["seed"]): {x["id"]: x["text"] for x in r["rows"] if x["outcome"] == "ok"}
             for r in runs if r["mode"] == "steady"}            # before the lead-in is dropped: every answer pairs
    runs = [{**r, "rows": [x for x in r["rows"] if x["sched_s"] >= r["config"]["score"]["lead_in_s"]]}
            if r["mode"] == "steady" else r for r in runs]           # a steady run is scored after its lead-in
    lim = limits(runs, k)
    if not lim:
        raise ValueError(f"no steady runs at rate {REF_RATE} to derive the limits from")
    steady = defaultdict(dict)                 # (arm, phase, phase_s, rate) -> seed -> attainment
    for run in runs:
        if run["mode"] == "steady":
            steady[run["arm"], run["only"], run["phase_s"], run["rate"]][run["seed"]] = attainment(run, lim)[run["only"]]
    cells = defaultdict(list)
    for run in runs:
        if run["mode"] == "shift":
            cells[run["arm"], run["phase_s"], run["order"], run["rate"], run["sessions"]].append(run)
    out = []
    for (arm, phase_s, order, rate, mode), reps in cells.items():
        names = list(dict.fromkeys(s["phase"] for s in reps[0]["config"]["stream"]))
        own = {n: steady[arm, n, phase_s, rate] for n in names}
        if not all(any(v is not None for v in own[n].values()) for n in names):
            raise ValueError(f"{arm}: no steady requests past the lead-in for every phase at phase_s {phase_s}, rate {rate}")
        base = {n: fmean(v for v in own[n].values() if v is not None) for n in names}
        att, ret, ada, ans = [], [], [], []
        for run in reps:
            a = attainment(run, lim)
            att.append(a)
            ret.append({n: a[n] / (own[n].get(run["seed"]) or base[n]) if a[n] is not None and base[n] else None
                        for n in names})
            ada.append(adaptation(run, lim, base, window_s))
            ans.append(answers(run, {n: texts.get((arm, n, phase_s, rate, run["seed"]), {}) for n in names}))
        mean = lambda d: fmean(v for v in d.values() if v is not None)
        phases = {n: {"attainment": ci([a[n] for a in att]), "steady": round(base[n], 4),
                      "retention": ci([r[n] for r in ret]), "adapt_s": ci([d.get(n) for d in ada]),
                      "answers_same": ci([a[n][0] for a in ans]), "answers_prefix": ci([a[n][1] for a in ans])} for n in names}
        worst = min((n for n in names if phases[n]["attainment"]), key=lambda n: phases[n]["attainment"][0])
        out.append({"arm": arm, "phase_s": phase_s, "order": order, "rate": rate, "sessions": mode, "repeats": len(reps),
                    "attainment": ci([mean(a) for a in att]), "worst_phase": worst,
                    "worst": phases[worst]["attainment"], "retention": ci([mean(r) for r in ret]),
                    "adapt_s": ci([mean(d) for d in ada]),
                    "answers_same": ci([mean({n: v[0] for n, v in a.items()}) for a in ans]),
                    "answers_min": reps[0]["config"]["score"].get("answers_min"), "client_kept": all(r["headroom"]["kept"] for r in reps),
                    "phases": phases})
    return {"k": k, "window_s": window_s, "limits_s": {"/".join(key): round(v, 5) for key, v in sorted(lim.items())},
            "cells": sorted(out, key=lambda c: (c["phase_s"], c["order"], c["rate"], c["sessions"], c["arm"]))}


def table(res: dict) -> str:
    """The cells as a markdown table: mean [95% interval]."""
    f = lambda c, pct=True: "-" if c is None else (f"{c[0]:.1%} [{c[1]:.1%}, {c[2]:.1%}]" if pct
                                                    else f"{c[0]:.1f} [{c[1]:.1f}, {c[2]:.1f}]")
    failed = lambda c: " FAIL" if c["answers_min"] is not None and c["answers_same"] and c["answers_same"][0] < c["answers_min"] else ""
    rows = ["| phase s | order | rate | sessions | arm | n | attainment | worst phase | retention | adapt s | same answers | client |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        rows.append(f"| {c['phase_s']} | {c['order']} | {c['rate']} | {c['sessions']} | {c['arm']} | {c['repeats']} | "
                    f"{f(c['attainment'])} | {c['worst_phase']} {f(c['worst'])} | {f(c['retention'])} | "
                    f"{f(c['adapt_s'], False)} | {f(c['answers_same'])}{failed(c)} | {'kept' if c['client_kept'] else 'LATE'} |")
    return "\n".join(rows)
