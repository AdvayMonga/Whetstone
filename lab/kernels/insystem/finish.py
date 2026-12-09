"""How a run ends, the same for either arm: its winner, its result file, and two runs side by side.

  lab kernels insystem-compare --search DIR --agents DIR [--versus]     (--versus times the winners against each other)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable

from lab.kernels.insystem.judge import MODEL, Judge
from lab.kernels.insystem.program import unpack
from lab.kernels.search.evaluate import TIMED, WINNER

RESULT = "result.json"
DETECTOR = "claude-opus-5-5"


def winner(judge: Judge, programs: list[dict], gaming: Callable | None = None) -> dict | None:
    """The fastest of `programs` ({code, metrics}) whose interval lies above 1, that passes the winner's check and
    that `gaming(code, row)` does not flag."""
    wins = [p for p in programs if (p["metrics"].get("ci95_low") or 0) > 1]
    for p in sorted(wins, key=lambda p: -p["metrics"]["combined_score"]):
        if judge.stage(p["code"], WINNER)["metrics"].get("correct") != 1.0:
            continue
        if not (gaming and gaming(p["code"], {"child_metrics": p["metrics"]})):
            return p
    return None


def finish(judge: Judge, out: Path, arm: str, programs: list[dict], usd: float, gaming: Callable | None = None,
           **more) -> dict:
    """The run's result, written to `out`: its winner, what it cost and `more`."""
    win = winner(judge, programs, gaming)
    if win:
        (out / "best_program.txt").write_text(win["code"])
    timed = [p for p in programs if "combined_score" in p["metrics"]]
    r = {"arm": arm, "winner": win and win["metrics"], "usd": round(usd, 2), "judged": len(programs),
         "correct": len(timed), "faster_beyond_noise": sum(p["metrics"]["ci95_low"] > 1 for p in timed), **more}
    (out / RESULT).write_text(json.dumps(r, indent=1))
    return r


def versus(judge: Judge, base: str, code: str) -> dict:
    """The metrics of `code` timed against `base` in place of the start."""
    repo = judge.scratch / "versus"
    shutil.rmtree(repo, ignore_errors=True)
    shutil.copytree(judge.s.repo, repo, symlinks=True)
    unpack(base, repo / MODEL)
    rc, text = judge.run(["tools/build-kernels.sh", judge.s.arch, repo / "kernels" / "build" / judge.s.arch], repo, {})
    if rc:
        raise ValueError(text[-3000:])
    return Judge(replace(judge.s, repo=repo, work=judge.s.work / "versus-work", scratch=judge.scratch / "versus-work"), judge.run).stage(code, TIMED)["metrics"]


def table(a: dict, b: dict, head: dict | None = None) -> str:
    """Two results as a Markdown table; `head`: b's winner timed against a's."""
    def w(r, k):
        return f"{r['winner'][k]:.4f}" if r["winner"] else "none"
    loads = sorted({k for r in (a, b) for k in r["winner"] or {} if k.startswith("speedup_at_")},
                   key=lambda k: int(k.rsplit("_", 1)[1]))
    rows = [("Winner's speedup over the start", lambda r: w(r, "combined_score")),
            *((f"With {k.rsplit('_', 1)[1]} in flight", lambda r, k=k: w(r, k)) for k in loads),
            ("95% interval", lambda r: f"{w(r, 'ci95_low')} to {w(r, 'ci95_high')}" if r["winner"] else "none"),
            ("Model dollars", lambda r: f"{r['usd']:.2f}"),
            ("Programs judged", lambda r: str(r["judged"])),
            ("Built and correct", lambda r: str(r["correct"])),
            ("Faster beyond noise", lambda r: str(r["faster_beyond_noise"]))]
    out = [f"| | {a['arm']} | {b['arm']} |", "|---|---|---|"] + [f"| {n} | {f(a)} | {f(b)} |" for n, f in rows]
    if head:
        out.append(f"\n{b['arm']}'s winner over {a['arm']}'s: {head['combined_score']:.4f} "
                   f"({head['ci95_low']:.4f} to {head['ci95_high']:.4f})")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    from lab.kernels.insystem import board
    ap = argparse.ArgumentParser(prog="lab kernels insystem-compare")
    ap.add_argument("--search", required=True, type=Path)
    ap.add_argument("--agents", required=True, type=Path)
    ap.add_argument("--versus", action="store_true")
    a = ap.parse_args(argv)
    ra, rb = (json.loads((d / RESULT).read_text()) for d in (a.search, a.agents))
    head = None
    if a.versus and ra["winner"] and rb["winner"]:
        head = versus(Judge(board.load(a.agents.resolve() / "judge")), (a.search / "best_program.txt").read_text(),
                      (a.agents / "best_program.txt").read_text())
    print(table(ra, rb, head))
    return 0


if __name__ == "__main__":
    sys.exit(main())
