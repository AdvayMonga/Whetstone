"""A customer's request log as a workload: its conversations as records and its timing as an arrivals model.

  lab traffic import --log LOG.jsonl --out DIR

LOG has one logged chat request per line: `time` (epoch seconds or ISO 8601), `messages`, and optionally
`session_id`, `tools`, `max_tokens` and `output_tokens` (the completion's length). A session's requests are one
conversation while each one's messages extend the last's; a request that rewrites the history starts a new one.
DIR gets `requests.jsonl` (a workload: a task names it under [traffic], lab/goal.py) and `arrivals.json`. Each
record keeps when its requests arrived (`turn_arrivals_s`, from the log's first), which the bursty regime replays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .arrivals import cut, fit

MIN_REQUESTS = 50     # fewer cannot fit the timing


def _time(v) -> float:
    return float(v) if isinstance(v, (int, float)) else datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()


def read(path: Path) -> list[dict]:
    """The log's requests, sorted by time; a request without a session is a session of its own."""
    out = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if "time" not in r or not r.get("messages"):
            raise ValueError(f"{path}:{n}: a logged request needs `time` and `messages`")
        out.append({**r, "time": _time(r["time"]), "session_id": str(r.get("session_id") or f"#{n}")})
    return sorted(out, key=lambda r: r["time"])


def conversations(requests: list[dict]) -> list[list[dict]]:
    """Each session's requests split where one's messages do not extend the last's."""
    by: dict[str, list[list[dict]]] = defaultdict(list)
    for r in requests:
        convs = by[r["session_id"]]
        last = convs[-1][-1] if convs else None
        if last is not None and r["messages"][:len(last["messages"])] == last["messages"]:
            convs[-1].append(r)
        else:
            convs.append([r])
    return [c for convs in by.values() for c in convs]


def record(conv: list[dict], k: int, t0: float = 0.0) -> dict:
    """A conversation as a workload record: the last request's history, where each turn's ends and when it arrived
    (seconds after `t0`), and its lengths."""
    last = conv[-1]
    rec = {"id": f"log-{k}", "session_id": last["session_id"], "turn_index": 0, "messages": last["messages"],
           "turn_ends": [len(r["messages"]) for r in conv],
           "turn_arrivals_s": [round(r["time"] - t0, 3) for r in conv], "max_tokens": max(r.get("max_tokens") or 0 for r in conv)
           or None}
    if last.get("tools"):
        rec["tools"] = last["tools"]
    if all(r.get("output_tokens") for r in conv):
        rec["expected_turn_output_tokens"] = [int(r["output_tokens"]) for r in conv]
    return rec


def build(log: Path, out: Path) -> dict:
    """`requests.jsonl` and `arrivals.json` in `out`; returns a summary."""
    requests = read(log)
    if len(requests) < MIN_REQUESTS:
        raise ValueError(f"{log}: {len(requests)} requests; the timing needs at least {MIN_REQUESTS}")
    convs = conversations(requests)
    sittings = [s for c in convs for s in cut([r["time"] for r in c])]
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests.jsonl").write_text("".join(json.dumps(record(c, k, requests[0]["time"])) + "\n" for k, c in enumerate(convs)))
    digest = hashlib.sha256(Path(log).read_bytes()).hexdigest()
    (out / "arrivals.json").write_text(json.dumps({"source": {"log_sha256": digest}, "fit": fit(sittings)}, indent=1))
    span_h = (requests[-1]["time"] - requests[0]["time"]) / 3600
    return {"requests": len(requests), "conversations": len(convs), "sittings": len(sittings),
            "turns_mean": round(len(requests) / len(sittings), 2), "span_h": round(span_h, 2),
            "with_lengths": sum(1 for c in convs if all(r.get("output_tokens") for r in c))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab traffic", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="a request log as a workload and an arrivals model")
    imp.add_argument("--log", type=Path, required=True)
    imp.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        print(json.dumps(build(a.log, a.out)))
    except (ValueError, OSError) as e:
        print(f"lab traffic import: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
