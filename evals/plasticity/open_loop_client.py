"""The open-loop client: every request of a schedule sent at its time to a streaming OpenAI-compatible server,
one raw row per request. Stdlib only; times are seconds on the run clock."""
from __future__ import annotations

import asyncio
import json
import random
import time
import urllib.parse
from pathlib import Path

from evals.loadgen.timed_chat_request import _lines

LAG_OK_S = 0.005        # the client kept its send times when the p99 send lag is within this
LEAD_S = 0.1            # a request's connection is opened this long before its send time


def _ids(key: str, n: int, vocab: int) -> list[int]:
    return random.Random(key).choices(range(1, vocab), k=n)


def turns(rec: dict, key: str, vocab: int, think_max_s: float, max_len: int) -> list[dict]:
    """A recorded session's turns: each one's prompt, output length and the think time before it."""
    out = []
    if "requests" in rec:                    # WekaTrace: equal hash blocks of a session are equal token ids
        size, cache = rec.get("block_size", 64), {}
        for r in rec["requests"]:
            if "hash_ids" not in r:          # a subagent group: only the main agent's turns are replayed
                continue
            if r["in"] + r["out"] > max_len:     # the session ends where it outgrows the model's context
                break
            for b in r["hash_ids"]:
                if b not in cache:
                    cache[b] = _ids(f"{key}:{b}", size, vocab)
            ids = [x for b in r["hash_ids"] for x in cache[b]][:r["in"]]
            out.append({"prompt": ids, "in": len(ids), "out": max(1, r["out"]), "fixed": True,
                        "think_s": min(think_max_s, r.get("think_time", 0.0)) if out else 0.0})
        return out
    exp, at = rec.get("expected_turn_output_tokens"), rec["turn_arrivals_s"]     # a `lab traffic import` record
    for i, end in enumerate(rec["turn_ends"]):
        out.append({"messages": rec["messages"][:end], "in": None, "out": exp[i] if exp else rec.get("max_tokens") or 256,
                    "fixed": bool(exp), "think_s": min(think_max_s, at[i] - at[i - 1]) if i else 0.0})
    return out


def _message(url: str, model: str, rid: str, session: str | None, out: int, fixed: bool = True, prompt=None,
             messages=None) -> bytes:
    """The whole HTTP request, ready to write."""
    body = {"model": model, "max_tokens": out, "temperature": 0.0, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    body.update({"prompt": prompt} if messages is None else {"messages": messages})
    if fixed:
        body["ignore_eos"] = True
    data, u = json.dumps(body).encode(), urllib.parse.urlsplit(url)
    path = u.path.rstrip("/") + ("/v1/completions" if messages is None else "/v1/chat/completions")
    head = {"Host": u.netloc, "Content-Type": "application/json", "Content-Length": len(data), "Connection": "close",
            "X-Request-Id": rid, **({"X-Session-Id": session} if session else {})}
    return f"POST {path} HTTP/1.1\r\n".encode() + "".join(f"{k}: {v}\r\n" for k, v in head.items()).encode() + b"\r\n" + data


def build(cfg: dict, sched: dict, url: str) -> tuple[list, list]:
    """Every prompt of the schedule, encoded: [(request, message)] and [(session, [turn with its message])]."""
    run, model, seed = cfg["run"], cfg["model"]["name"], sched["seed"]
    max_len = cfg["model"]["max_model_len"]
    opens = [(q, _message(url, model, q["id"], None, q["out"], prompt=_ids(f"{seed}:{q['id']}", q["in"], run["vocab"])))
             for q in sched["requests"]]
    sessions = []
    if sched["agent_sessions"]:
        recs = [json.loads(x) for x in Path(run["traces"]).expanduser().read_text().splitlines() if x.strip()]
        random.Random(f"{seed}:traces").shuffle(recs)
        for s in sched["agent_sessions"]:
            ts = turns(recs[s["pick"] % len(recs)], f"{seed}:{s['id']}", run["vocab"], run["think_max_s"], max_len)
            for k, t in enumerate(ts):
                t["msg"] = _message(url, model, f"{s['id']}-t{k}", s["id"], t["out"], t["fixed"], t.pop("prompt", None),
                                    t.pop("messages", None))
            sessions.append((s, ts))
    return opens, sessions


def _row(rid: str, phase: str, cls: str, sched_s: float, n_in, n_out: int, session=None, turn=None) -> dict:
    return {"id": rid, "phase": phase, "class": cls, "session": session, "turn": turn, "sched_s": sched_s,
            "send_s": None, "first_s": None, "token_s": [], "end_s": None, "in_tokens": n_in, "max_tokens": n_out,
            "prompt_tokens": None, "out_tokens": 0, "cached_tokens": None, "outcome": "error", "http": None, "detail": "", "text": ""}


async def send(url: str, msg: bytes, row: dict, clock, timeout_s: float) -> dict:
    """One streamed request, written at the row's scheduled time: its send, token and end times, the server's
    token counts and the outcome."""
    u, writer = urllib.parse.urlsplit(url), None
    try:
        await asyncio.sleep(row["sched_s"] - LEAD_S - clock())
        reader, writer = await asyncio.open_connection(u.hostname, u.port)
        await asyncio.sleep(row["sched_s"] - clock())
        async with asyncio.timeout(timeout_s):
            row["send_s"] = clock()
            writer.write(msg)
            await writer.drain()
            row["http"] = int((await reader.readline()).split()[1])
            chunked = False
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                chunked |= line.lower().startswith(b"transfer-encoding") and b"chunked" in line.lower()
            if row["http"] != 200:
                row["outcome"] = "shed" if row["http"] in (429, 503) else "error"
                row["detail"] = (await reader.read(200)).decode("utf-8", "replace")
                return row
            ended = False
            async for raw in _lines(reader, chunked):
                line = raw.strip()
                data = line[5:].strip() if line.startswith(b"data:") else b""
                if not data:
                    continue
                if data == b"[DONE]":
                    ended = True
                    continue
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                    row["prompt_tokens"], row["out_tokens"] = usage.get("prompt_tokens"), usage.get("completion_tokens") or 0
                    row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    text = ch.get("text") or d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                    if text:
                        row["token_s"].append(round(clock(), 5))
                        row["text"] += text
                    ended |= bool(ch.get("finish_reason"))
            row["outcome"] = "ok" if row["token_s"] and ended else "error"
            row["detail"] = "" if row["outcome"] == "ok" else "the stream ended without tokens or a finish"
    except TimeoutError:
        row["outcome"] = "timeout"
    except (OSError, asyncio.IncompleteReadError, ValueError, IndexError) as e:
        row["detail"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        if writer is not None:
            writer.close()
        row["end_s"] = clock()
        row["first_s"] = row["token_s"][0] if row["token_s"] else None
        row["out_tokens"] = row["out_tokens"] or len(row["token_s"])      # no usage: one token per streamed chunk
    return row


async def drive(url: str, opens: list, sessions: list, timeout_s: float) -> tuple[list[dict], float]:
    """Run the built schedule; returns the rows by scheduled time and the wall-clock time of the run clock's zero."""
    rows, wall, t0 = [], time.time(), time.perf_counter()
    clock = lambda: time.perf_counter() - t0

    async def one(q, msg):
        rows.append(await send(url, msg, _row(q["id"], q["phase"], q["class"], q["at_s"], q["in"], q["out"]), clock, timeout_s))

    async def session(s, ts):
        k = int(s["from"] * len(ts))
        for seg in s["segments"]:
            at = seg["start_s"]
            while k < len(ts) and at < seg["end_s"]:
                t = ts[k]
                row = _row(f"{s['id']}-t{k}", seg["phase"], seg["class"], round(at, 6), t["in"], t["out"], s["id"], k)
                rows.append(await send(url, t["msg"], row, clock, timeout_s))
                k += 1
                if k < len(ts):                 # the next turn follows this one's end
                    at = clock() + seg.get("gap_s", ts[k]["think_s"])

    await asyncio.gather(*[one(q, m) for q, m in opens], *[session(s, ts) for s, ts in sessions])
    return sorted(rows, key=lambda r: r["sched_s"]), wall


def headroom(rows: list[dict]) -> dict:
    """Whether the client kept to its send times: how late each request left, against its scheduled time."""
    lag = sorted(r["send_s"] - r["sched_s"] for r in rows if r["send_s"] is not None)
    if not lag:
        return {"n": 0, "kept": False}
    p = lambda q: round(lag[min(len(lag) - 1, int(q * len(lag)))] * 1e3, 3)
    return {"n": len(lag), "lag_p50_ms": p(0.5), "lag_p99_ms": p(0.99), "lag_max_ms": p(1.0),
            "kept": p(0.99) <= LAG_OK_S * 1e3}
