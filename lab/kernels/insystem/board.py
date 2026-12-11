"""The board the agents share: every judged program with its measurements, and what the agents post.

  python -m lab.kernels.insystem.board --work DIR --agent NAME judge NOTE     (in an engine checkout)
  python -m lab.kernels.insystem.board --work DIR --agent NAME check NOTE     (built and checked, not timed)
  python -m lab.kernels.insystem.board --work DIR --agent NAME time LOAD NOTE (checked, timed under one load)
  python -m lab.kernels.insystem.board --work DIR --agent NAME post TEXT
  python -m lab.kernels.insystem.board --work DIR read | show ID
  python -m lab.kernels.insystem.board --work DIR take      (the best program into this checkout)
  python -m lab.kernels.insystem.board --work DIR profile   (ncu counters of this checkout's program)
Every command of an agent also prints the rows the other agents added since that agent's last command (`news`).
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

from lab.kernels.insystem.judge import MODEL, Judge, Settings, wins
from lab.kernels.insystem.program import pack, unpack
from lab.kernels.search.evaluate import CHECK, COUNTERS, TIMED

ROWS, SETTINGS, BEST = "board.jsonl", "settings.json", "best.json"


def save(s: Settings) -> None:
    s.work.mkdir(parents=True, exist_ok=True)
    (s.work / SETTINGS).write_text(json.dumps(asdict(s), default=str))


def load(work: Path) -> Settings:
    d = json.loads((work / SETTINGS).read_text())
    return Settings(**{k: tuple(v) if isinstance(v, list) else Path(v) if isinstance(Settings.__annotations__[k], str)
                       and "Path" in Settings.__annotations__[k] and v is not None else v for k, v in d.items()})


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


def tried(judge: Judge, code: str, agent: str, note: str, load: int | None) -> dict:
    """The row of `code` built and checked and, with `load`, timed under it alone; the program is kept."""
    r = judge.quick(code, load)
    error = (r["artifacts"].get("error") or "")[-1500:]
    row = add(judge.s.work, {"agent": agent, "program": kept(judge.s.work, code), "note": note,
                             "quick": r["metrics"], **({"error": error} if error else {})})
    return {**row, **({"times": json.loads(r["artifacts"]["times"])} if r["artifacts"].get("times") else {})}


def best(work: Path) -> dict | None:
    """The best program's row, or None while nothing beats the start."""
    return json.loads((work / BEST).read_text()) if (work / BEST).exists() else None


def judged(judge: Judge, code: str, agent: str, note: str) -> dict:
    """The row of `code` built, checked and timed; the program is kept under its id. It becomes the best when it
    `wins`, it scores above the best, it is faster than the best beyond noise when timed against it (`over_best`)
    and it passes the full check."""
    pid = kept(judge.s.work, code)
    r = judge.stage(code, TIMED)
    error = (r["artifacts"].get("error") or "")[-1500:]
    row = {"agent": agent, "program": pid, "note": note, "metrics": r["metrics"], **({"error": error} if error else {})}
    m, top = r["metrics"], best(judge.s.work)
    if wins(m) and m["combined_score"] > ((top or {}).get("metrics") or {}).get("combined_score", 1):
        if top:
            try:
                row["over_best"] = judge.versus(code, (judge.s.work / "programs" / top["program"]).read_text())
            except ValueError as e:
                row["error"] = str(e)[-1500:]
        if not top or row.get("over_best", {}).get("ci95_low", 0) > 1:
            full = judge.stage(code, CHECK)
            row["best"] = full["metrics"].get("correct") == 1.0
            if not row["best"]:
                row["error"] = (full["artifacts"].get("error") or "")[-1500:]
    row = add(judge.s.work, row)
    if row.get("best") and m["combined_score"] > ((best(judge.s.work) or {}).get("metrics") or {}).get(
            "combined_score", 1):
        (judge.s.work / (BEST + ".tmp")).write_text(json.dumps(row))
        (judge.s.work / (BEST + ".tmp")).replace(judge.s.work / BEST)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.kernels.insystem.board")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--agent", default="")
    ap.add_argument("command", choices=["judge", "check", "time", "post", "read", "show", "take", "profile"])
    ap.add_argument("text", nargs="*")
    a = ap.parse_args(argv)
    a.load = int(a.text.pop(0)) if a.command == "time" else None
    a.text = " ".join(a.text)
    if a.command == "judge":
        print(json.dumps(judged(Judge(load(a.work)), pack(Path.cwd() / MODEL), a.agent, a.text)))
    elif a.command in ("check", "time"):
        print(json.dumps(tried(Judge(load(a.work)), pack(Path.cwd() / MODEL), a.agent, a.text, a.load)))
    elif a.command == "post":
        print(json.dumps(add(a.work, {"agent": a.agent, "text": a.text})))
    elif a.command == "read":
        print("\n".join(json.dumps(r) for r in rows(a.work)))
    elif a.command == "profile":
        print(json.dumps(Judge(load(a.work)).stage(pack(Path.cwd() / MODEL), COUNTERS)["artifacts"]))
    elif a.command == "show":
        print((a.work / "programs" / a.text).read_text())
    else:
        row = best(a.work)
        if row:
            unpack((a.work / "programs" / row["program"]).read_text(), Path.cwd() / MODEL)
        print(json.dumps(row))
    if a.agent and a.command != "read":
        print(json.dumps({"news": news(a.work, a.agent)}))
    elif a.agent:
        news(a.work, a.agent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
