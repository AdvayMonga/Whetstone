"""The board the agents share: every judged program with its measurements, and what the agents post.

  python -m lab.kernels.insystem.board --work DIR --agent NAME judge NOTE     (in an engine checkout)
  python -m lab.kernels.insystem.board --work DIR --agent NAME post TEXT
  python -m lab.kernels.insystem.board --work DIR read | show ID
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from lab.kernels.insystem.judge import MODEL, Judge, Settings
from lab.kernels.insystem.program import pack
from lab.kernels.search.evaluate import TIMED

ROWS, SETTINGS = "board.jsonl", "settings.json"


def save(s: Settings) -> None:
    s.work.mkdir(parents=True, exist_ok=True)
    (s.work / SETTINGS).write_text(json.dumps(asdict(s), default=str))


def load(work: Path) -> Settings:
    d = json.loads((work / SETTINGS).read_text())
    return Settings(**{k: Path(v) if isinstance(v, str) and k != "arch" else v for k, v in d.items()})


def rows(work: Path) -> list[dict]:
    path = work / ROWS
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def add(work: Path, row: dict) -> dict:
    """Append `row` with its time."""
    row = {"at": round(time.time()), **row}
    with open(work / ROWS, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row) + "\n")
    return row


def judged(judge: Judge, code: str, agent: str, note: str) -> dict:
    """The row of `code` built, checked and timed; the program is kept under its id."""
    pid = hashlib.sha256(code.encode()).hexdigest()[:12]
    (judge.s.work / "programs").mkdir(parents=True, exist_ok=True)
    (judge.s.work / "programs" / pid).write_text(code)
    r = judge.stage(code, TIMED)
    error = (r["artifacts"].get("error") or "")[-1500:]
    return add(judge.s.work, {"agent": agent, "program": pid, "note": note, "metrics": r["metrics"],
                              **({"error": error} if error else {})})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.kernels.insystem.board")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--agent", default="")
    ap.add_argument("command", choices=["judge", "post", "read", "show"])
    ap.add_argument("text", nargs="?", default="")
    a = ap.parse_args(argv)
    if a.command == "judge":
        print(json.dumps(judged(Judge(load(a.work)), pack(Path.cwd() / MODEL), a.agent, a.text)))
    elif a.command == "post":
        print(json.dumps(add(a.work, {"agent": a.agent, "text": a.text})))
    elif a.command == "read":
        print("\n".join(json.dumps(r) for r in rows(a.work)))
    else:
        print((a.work / "programs" / a.text).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
