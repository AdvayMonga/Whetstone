"""An agent kept inside its directory: its shell sandboxed (it reads its directory and Python, reaches no network),
its file tools held to the same paths, and its commands run for it by the run, outside the sandbox."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from lab.infra.sandbox import jail

TOOLS = ["Read", "Grep", "Edit", "Write", "Bash"]
ASKED, ANSWERED = ".asked", ".answered"
CLIENT = """#!/bin/bash
# Asks the run for this command and prints its answer.
cd "$(dirname "$0")" && id=$$-$RANDOM
printf '%s\\0' {first}"$@" > {asked}/$id.tmp && mv {asked}/$id.tmp {asked}/$id
until [ -e {answered}/$id ]; do sleep 0.2; done
cat {answered}/$id; code=$(cat {answered}/$id.code); rm -f {answered}/$id {answered}/$id.code; exit "$code"
"""
NOFOLLOW = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


def commands(ws: Path, names: dict) -> None:
    """Write `ws`'s commands: {file name: the word it puts before its arguments, or None}."""
    for d in (ASKED, ANSWERED):
        (ws / d).mkdir(exist_ok=True)
    for name, first in names.items():
        (ws / name).write_text(CLIENT.format(first=f"{first} " if first else "", asked=ASKED, answered=ANSWERED))
        (ws / name).chmod(0o755)


def _real(fd: int, name: str, flags: int) -> int:
    """`name` under the directory `fd`, opened only when it is not a link."""
    return os.open(name, flags | NOFOLLOW, 0o644, dir_fd=fd)


def answer(ws: Path, argv: list[str], env: dict, files: tuple = ()) -> int:
    """Run each command asked for in `ws` (`argv`, then its words) and write its answer; returns how many.
    Nothing is read or written through a link, and none is run while one of `files` is a link."""
    root = os.open(ws, os.O_RDONLY | os.O_DIRECTORY)
    try:
        asked, answered = (_real(root, d, os.O_RDONLY | os.O_DIRECTORY) for d in (ASKED, ANSWERED))
    except OSError:
        os.close(root)
        return 0
    done = 0
    try:
        for name in sorted(n for n in os.listdir(asked) if not n.endswith(".tmp")):
            try:
                with os.fdopen(_real(asked, name, os.O_RDONLY), "rb") as f:
                    words = f.read().decode(errors="replace").split("\0")[:-1]
            except OSError:
                continue
            if any((ws / f).is_symlink() for f in files):
                code, text = 2, f"one of {', '.join(files)} is a link\n"
            else:
                r = subprocess.run([*argv, *words], cwd=ws, env=env, capture_output=True, text=True)
                code, text = r.returncode, r.stdout + r.stderr
            try:
                for out, body in ((f"{name}.code", str(code)), (f"{name}.tmp", text)):
                    with os.fdopen(_real(answered, out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC), "w") as f:
                        f.write(body)
                os.replace(f"{name}.tmp", name, src_dir_fd=answered, dst_dir_fd=answered)
                os.unlink(name, dir_fd=asked)
            except OSError:
                continue
            done += 1
    finally:
        for fd in (asked, answered, root):
            os.close(fd)
    return done


def serve(ws: Path, argv: list[str], env: dict, files: tuple = ()) -> threading.Event:
    """Answer `ws`'s commands on a thread until the returned event is set."""
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            if not answer(ws, argv, env, files):
                time.sleep(0.1)
    threading.Thread(target=loop, daemon=True).start()
    return stop


def guard(read: list[Path], write: list[Path]):
    """A PreToolUse hook: a file tool is refused a path outside `read` (Edit and Write: outside `write`), links followed."""
    read, write = ([Path(p).resolve() for p in ps] for ps in (read, write))

    async def hook(data: dict, tool_use_id=None, context=None) -> dict:
        roots = write if data.get("tool_name") in ("Edit", "Write") else read
        given = data.get("tool_input") or {}
        path = (Path(data.get("cwd") or write[0]) / Path(given.get("file_path") or given.get("path") or ".").expanduser()).resolve()
        if any(path == r or r in path.parents for r in roots):
            return {}
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                       "permissionDecisionReason": f"{path} is outside your directory"}}
    return hook


def options(ws: Path, hidden: list[Path]) -> dict:
    """Session options that keep an agent's shell and file tools inside `ws` and away from `hidden`, with no
    network; {} when the jail is waived (LAB_NO_JAIL=1)."""
    if not jail.required():
        return {}
    from claude_agent_sdk import HookMatcher
    box = jail.settings([ws], Path(sys.prefix), [])
    box["filesystem"]["denyRead"] += [str(Path(p).resolve()) for p in hidden]
    box["network"]["strictAllowlist"] = True
    link = Path(sys.executable)
    while link.is_symlink():                     # an interpreter reached through links: each link's own tree
        link = link.parent / os.readlink(link)
        box["filesystem"]["allowRead"].append(str(link.parent.parent))
    seen = [Path(p) for p in box["filesystem"]["allowRead"]]
    return {"tools": TOOLS, "allowed_tools": TOOLS,
            "sandbox": {**box, "enabled": True, "failIfUnavailable": True, "allowUnsandboxedCommands": False},
            "hooks": {"PreToolUse": [HookMatcher(matcher="Read|Grep|Edit|Write", hooks=[guard(seen, [ws])],
                                                 on_failure="block")]}}
