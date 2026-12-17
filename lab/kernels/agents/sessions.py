"""An agent's sessions and the budget the agents share: a session is given the budget a slice at a time and goes on,
when its turn ends, for as long as the budget lasts."""
from __future__ import annotations

import json
from pathlib import Path

MODEL_NAME = "claude-opus-5-5"
TOOLS = ["Read", "Grep", "Glob", "Edit", "Write", "Bash"]
SLICE = 10.0                                     # dollars a session is given at a time
LEAST = 0.5                                      # a slice smaller than this is not started
AGAIN = "This machine stopped and started again. Your session and your checkout are as they were."
MORE = "Your turn ended. ${left:.2f} of the shared budget is left."


class Pool:
    """The shared budget: `take` reserves a slice, `settle` replaces the reservation with what was spent."""

    def __init__(self, total: float, spent: float = 0.0):
        self.total, self.spent, self.held = total, spent, 0.0

    @property
    def left(self) -> float:
        return self.total - self.spent - self.held

    def take(self) -> float:
        grant = min(SLICE, self.left)
        if grant < LEAST:
            return 0.0
        self.held += grant
        return grant

    def settle(self, grant: float, cost: float) -> None:
        self.held -= grant
        self.spent += cost


async def sessions(name: str, ws: Path, kept: bool, first: str, logs: Path, system: str, pool: Pool,
                   ask=None, more: dict | None = None) -> dict:
    """One agent working in `ws`, until the pool is dry: {usd, uncounted (the slices of it that were stopped)}.
    `logs/NAME.json` holds its session, the session's cost so far (`total`) and the agent's dollars; the session
    goes on only when `ws` was `kept` from before. `ask(prompt, options)` yields a session's messages (default:
    the SDK's); `more` is added to every session's options."""
    state = logs / f"{name}.json"
    had = {"uncounted": 0, "usd": 0.0, "total": 0.0, **(json.loads(state.read_text()) if state.exists() else {})}
    if had.pop("open", False):
        had["uncounted"] += 1
    if not kept:
        had.pop("session", None)
        had["total"] = 0.0
    prompt = AGAIN if had.get("session") else first
    if ask is None:
        from claude_agent_sdk import ClaudeAgentOptions, query

        def ask(prompt, o):
            return query(prompt=prompt, options=ClaudeAgentOptions(**o))
    while grant := pool.take():
        options = dict(model=MODEL_NAME, system_prompt=system, cwd=str(ws), setting_sources=[], tools=TOOLS,
                       allowed_tools=TOOLS, permission_mode="dontAsk", max_budget_usd=grant, resume=had.get("session"), **(more or {}))
        had["open"] = True
        state.write_text(json.dumps(had))
        cost = None
        with open(logs / f"{name}.log", "a") as log:
            try:
                async for msg in ask(prompt, options):
                    log.write(repr(msg)[:4000] + "\n")
                    log.flush()
                    sid = getattr(msg, "session_id", None) or (getattr(msg, "data", None) or {}).get("session_id")
                    if sid and had.get("session") != sid:
                        had["session"] = sid
                        state.write_text(json.dumps(had))
                    if hasattr(msg, "total_cost_usd"):       # the session's cost so far, over all its slices
                        cost = float(msg.total_cost_usd or 0.0) - had["total"]
            except Exception as e:                           # noqa: BLE001  the SDK raises when a slice is spent
                log.write(f"ended: {e}\n")
                if "budget" not in str(e).lower():
                    raise
        cost = grant if cost is None else cost
        pool.settle(grant, cost)
        had.update(usd=had["usd"] + cost, total=had["total"] + cost, open=False)
        state.write_text(json.dumps(had))
        prompt = MORE.format(left=pool.left)
    return had
