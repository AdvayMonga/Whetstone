"""A run's schedule from a plasticity config: its phases, open-loop requests and agent sessions, by seed."""
from __future__ import annotations

import random
import tomllib
from pathlib import Path


def load(path: str | Path) -> dict:
    return tomllib.loads(Path(path).read_text())


def order(cfg: dict, shuffled: bool, seed: int) -> list[str]:
    """The phase names in run order; a shuffle keeps a resume phase after the phase it resumes."""
    names = list(dict.fromkeys(s["phase"] for s in cfg["stream"]))
    if shuffled:
        random.Random(f"{seed}:order").shuffle(names)
        by = {s["name"]: s for s in cfg["stream"]}
        for s in cfg["stream"]:
            if s["kind"] == "resume":
                a, b = names.index(by[s["resumes"]]["phase"]), names.index(s["phase"])
                if b < a:
                    names[a], names[b] = names[b], names[a]
    return names


def _arrivals(rng: random.Random, rate: float, duration_s: float) -> list[float]:
    """Poisson arrival offsets at `rate` per second inside `duration_s`."""
    t, out = 0.0, []
    while (t := t + rng.expovariate(rate)) < duration_s:
        out.append(round(t, 6))
    return out


def generate(cfg: dict, phase_s: float, seed: int, rate: float = 1.0, shuffled: bool = False,
             sessions: str = "idle", only: str | None = None) -> dict:
    """The schedule of a shifting run, or of phase `only` alone (the steady control). Each stream draws from its
    own seeded generator, so a phase alone has the requests it has in the shifting run."""
    names = [only] if only else order(cfg, shuffled, seed)
    start = {n: k * phase_s for k, n in enumerate(names)}
    reqs, sess = [], []
    for s in cfg["stream"]:
        rng = random.Random(f"{seed}:{s['name']}")
        if s["kind"] == "open" and s["phase"] in start:
            reqs += [{"id": f"{s['name']}-{k}", "at_s": round(start[s["phase"]] + t, 6), "phase": s["phase"],
                      "class": s["class"], "in": s["in"], "out": s["out"]}
                     for k, t in enumerate(_arrivals(rng, s["rate"] * rate, phase_s))]
        if s["kind"] != "sessions":
            continue
        r = next((x for x in cfg["stream"] if x.get("resumes") == s["name"] and x["phase"] in start), None)
        seg = lambda x, t: {"phase": x["phase"], "class": x["class"], "start_s": round(start[x["phase"]] + t, 6),
                            "end_s": start[x["phase"]] + phase_s}
        for k, t in enumerate(_arrivals(rng, s["rate"] * rate, phase_s)):
            segs = [seg(s, t)] if s["phase"] in start else []
            if segs and r and sessions == "trickle":        # occasional turns until the session resumes
                segs.append({"phase": "trickle", "class": s["class"], "gap_s": s["trickle_s"],
                             "start_s": round(segs[0]["end_s"] + rng.uniform(0, s["trickle_s"]), 6),
                             "end_s": round(start[r["phase"]] + t, 6)})
            if r:
                segs.append(seg(r, t))
            if segs:                                        # alone, a resume phase starts part-way through each session
                sess.append({"id": f"{s['name']}-{k}", "pick": k, "from": 0.0 if s["phase"] in start else r["from"],
                             "segments": segs})
    return {"phase_s": phase_s, "seed": seed, "rate": rate, "order": "shuffled" if shuffled else "fixed",
            "sessions": sessions, "only": only,
            "phases": [{"name": n, "start_s": start[n], "end_s": start[n] + phase_s} for n in names],
            "requests": sorted(reqs, key=lambda q: q["at_s"]), "agent_sessions": sess}
