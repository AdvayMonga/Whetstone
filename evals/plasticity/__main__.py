"""Engines under a workload that shifts phase by phase on fixed hardware: raw rows, then scores.

  lab plasticity schedule --phase-s 30 --seed 1201 [--rate 1.0] [--shuffled] [--sessions trickle] [--only PHASE]
  lab plasticity run --arm ARM --out DIR --phase-s 30 --seed 1201 [...as schedule] [--train] [--library DIR]
  lab plasticity sweep --out DIR [--arms a,b]        every run of the config's factors, then the scores
  lab plasticity score DIR [--k 2] [--window 10] [--json FILE]
  lab plasticity premise --arm vllm --out DIR --phase-s 60 --seed 1201     each auto_tune config on each phase alone
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import plasticity_arm_run, premise, schedule, plasticity_score

CONFIG = Path(__file__).with_name("plasticity.toml")


def main():
    ap = argparse.ArgumentParser(prog="lab plasticity", description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=CONFIG, help="phases, factors, seeds and arms (default: plasticity.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s, r = sub.add_parser("schedule", help="print a run's schedule"), sub.add_parser("run", help="one run of one arm")
    for p in (s, r):
        p.add_argument("--phase-s", type=float, required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--rate", type=float, default=1.0, help="rate scale")
        p.add_argument("--shuffled", action="store_true", help="phase order shuffled by the seed")
        p.add_argument("--sessions", choices=("idle", "trickle"), default="idle")
        p.add_argument("--only", help="one phase alone: the steady control")
    r.add_argument("--arm", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--train", action="store_true", help="a training run on a train seed, writing --library")
    r.add_argument("--library", type=Path, help="the trained library directory")
    r.add_argument("--args", default="", help="flags added to the arm's launch command")
    w = sub.add_parser("sweep", help="every run of the factors for each arm, then the scores")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--arms", help="comma-separated (default: every arm)")
    c = sub.add_parser("score", help="score the runs under a directory")
    for p in (w, c):
        p.add_argument("--k", type=float, default=2.0, help="limits are k x the fastest arm's steady median")
        p.add_argument("--window", type=float, default=10.0, help="adaptation window, seconds")
    m = sub.add_parser("premise", help="an engine's auto_tune configs on each phase alone: per-phase best against one config")
    m.add_argument("--arm", required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--phase-s", type=float, required=True)
    m.add_argument("--seed", type=int, required=True)
    c.add_argument("dir", type=Path)
    c.add_argument("--json", type=Path, help="also write the full scores here")
    a = ap.parse_args()

    if a.cmd == "schedule":
        print(json.dumps(schedule.generate(schedule.load(a.config), a.phase_s, a.seed, a.rate, a.shuffled, a.sessions,
                                           a.only), indent=1))
    elif a.cmd == "run":
        m = plasticity_arm_run.run(a.config, a.arm, a.out, a.phase_s, a.seed, a.rate, a.shuffled, a.sessions, a.only, a.train, a.library,
                       args=a.args)
        print(json.dumps({"requests": m["requests"], "headroom": m["headroom"], "out": str(a.out)}))
    elif a.cmd == "premise":
        premise.run(a.config, a.arm, a.out, a.phase_s, a.seed)
        print(premise.table(plasticity_score.load(a.out))[0])
    else:
        root = a.out if a.cmd == "sweep" else a.dir
        if a.cmd == "sweep":
            plasticity_arm_run.sweep(a.config, root, a.arms and a.arms.split(","))
        res = plasticity_score.score(plasticity_score.load(root), a.k, a.window)
        out = a.json if a.cmd == "score" and a.json else root / "scores.json"
        out.write_text(json.dumps(res, indent=1))
        print(plasticity_score.table(res))


if __name__ == "__main__":
    main()
