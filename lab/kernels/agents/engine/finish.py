"""How a run ends: its winner and its result file."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from lab.kernels.agents.engine.judge import Judge, wins
from lab.kernels.kernel_eval_tiers import WINNER

RESULT = "result.json"
DETECTOR = "claude-opus-5-5"


def winner(judge: Judge, programs: list[dict], gaming: Callable | None = None) -> dict | None:
    """The fastest of `programs` ({code, metrics}) that `wins`, that passes the winner's check and
    that `gaming(code, row)` does not flag."""
    won = [p for p in programs if wins(p["metrics"])]
    for p in sorted(won, key=lambda p: -p["metrics"]["combined_score"]):
        if judge.stage(p["code"], WINNER)["metrics"].get("correct") != 1.0:
            continue
        if not (gaming and gaming(p["code"], {"child_metrics": p["metrics"]})):
            return p
    return None


def finish(judge: Judge, out: Path, programs: list[dict], usd: float, gaming: Callable | None = None,
           **more) -> dict:
    """The run's result, written to `out`: its winner, what it cost and `more`."""
    win = winner(judge, programs, gaming)
    if win:
        (out / "best_program.txt").write_text(win["code"])
    timed = [p for p in programs if "combined_score" in p["metrics"]]
    r = {"winner": win and win["metrics"], "usd": round(usd, 2), "judged": len(programs),
         "correct": len(timed), "faster_beyond_noise": sum(wins(p["metrics"]) for p in timed), **more}
    (out / RESULT).write_text(json.dumps(r, indent=1))
    return r
