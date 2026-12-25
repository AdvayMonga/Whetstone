"""A mock streaming OpenAI-compatible engine for the plasticity tests: fixed latencies, an answer fixed by the
prompt, and slow for a while after a kind of request it has not seen (not in its library) first arrives."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import zlib
from pathlib import Path


def shape(headers: dict, body: dict) -> str:
    """The kind of a request: an agent session's turn, or its prompt size and answer length."""
    if "x-session-id" in headers:
        return "agent"
    return f"{len(body.get('prompt') or body.get('messages')).bit_length()}:{body['max_tokens']}"


async def serve(port: int, ttft_s: float, tpot_s: float, adapt_s: float, slow: float, library: Path | None,
                max_inflight: int | None, drift: bool):
    known = set(json.loads((library / "shapes.json").read_text())) if library and (library / "shapes.json").exists() else set()
    first, last, inflight = {}, {}, [0]

    async def handle(reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
            headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in head[1:])}
            if head[0].startswith("GET"):
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                return
            body = json.loads(await reader.readexactly(int(headers["content-length"])))
            if max_inflight is not None and inflight[0] >= max_inflight:
                writer.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 10\r\n\r\noverloaded")
                return
            inflight[0] += 1
            kind, now = shape(headers, body), time.monotonic()
            shifted = bool(first) and kind not in first          # not the first kind this server saw
            adapting = kind not in known and now - first.setdefault(kind, (now, shifted))[0] < adapt_s
            if kind not in known and not adapting:          # adapted: the library keeps it
                known.add(kind)
                if library:
                    (library / "shapes.json").write_text(json.dumps(sorted(known)))
            prompt, sid = body.get("prompt") or [], headers.get("x-session-id")
            cached = len(os.path.commonprefix([prompt, last.get(sid, [])])) if sid else 0
            if sid:
                last[sid] = prompt
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")

            def chunk(obj):
                line = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
                writer.write(f"{len(line):x}\r\n".encode() + line + b"\r\n")
            await asyncio.sleep(ttft_s * (slow if adapting else 1.0))
            n = body["max_tokens"]
            word = zlib.crc32(json.dumps(body.get("prompt") or body.get("messages")).encode()) + (
                1 if drift and adapting and first[kind][1] else 0)      # drift: another answer while adapting to a shift
            for i in range(n):
                chunk({"choices": [{"index": 0, "text": f"{(word + i) % 1000} "}]})
                await writer.drain()
                if i < n - 1:
                    await asyncio.sleep(tpot_s)
            chunk({"choices": [{"index": 0, "text": "", "finish_reason": "length"}]})
            chunk({"choices": [], "usage": {"prompt_tokens": len(prompt), "completion_tokens": n,
                                            "prompt_tokens_details": {"cached_tokens": cached}}})
            chunk(b"[DONE]")
            writer.write(b"0\r\n\r\n")
            inflight[0] -= 1
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            try:
                await writer.drain()
            except ConnectionError:
                pass
            writer.close()

    srv = await asyncio.start_server(handle, "127.0.0.1", port, backlog=4096)
    await srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ttft-s", type=float, default=0.02)
    ap.add_argument("--tpot-s", type=float, default=0.005)
    ap.add_argument("--adapt-s", type=float, default=0.0, help="how long a new kind of request stays slow")
    ap.add_argument("--slow", type=float, default=10.0, help="TTFT multiple while adapting")
    ap.add_argument("--library", type=Path, help="kinds already adapted to are read from and saved here")
    ap.add_argument("--max-inflight", type=int, help="answer 503 past this many requests in flight")
    ap.add_argument("--drift", action="store_true", help="answer differently while adapting after a shift")
    a = ap.parse_args()
    asyncio.run(serve(a.port, a.ttft_s, a.tpot_s, a.adapt_s, a.slow, a.library, a.max_inflight, a.drift))
