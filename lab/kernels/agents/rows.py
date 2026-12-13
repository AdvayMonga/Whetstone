"""The board's files: every row the agents add (`board.jsonl`), the programs kept under their ids, the best row."""
from __future__ import annotations

import fcntl
import hashlib
import json
import time
from pathlib import Path

ROWS, BEST = "board.jsonl", "best.json"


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


def news(work: Path, agent: str) -> list[dict]:
    """The other agents' rows since `agent` last asked."""
    mark = work / "seen" / agent
    mark.parent.mkdir(parents=True, exist_ok=True)
    seen = int(mark.read_text()) if mark.exists() else 0
    all_rows = rows(work)
    mark.write_text(str(len(all_rows)))
    return [r for r in all_rows[seen:] if r.get("agent") != agent]


def kept(work: Path, code: str) -> str:
    """The id `code` is kept under."""
    pid = hashlib.sha256(code.encode()).hexdigest()[:12]
    (work / "programs").mkdir(parents=True, exist_ok=True)
    (work / "programs" / pid).write_text(code)
    return pid


def best(work: Path) -> dict | None:
    """The best program's row, or None while nothing beats the start."""
    return json.loads((work / BEST).read_text()) if (work / BEST).exists() else None
