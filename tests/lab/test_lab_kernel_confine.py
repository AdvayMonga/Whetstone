"""An agent kept inside its directory (lab/kernels/agents/confine.py): its commands answered by the run, its file
tools and its shell's sandbox held to its directory."""
from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from lab.kernels.agents import confine

ECHO = [sys.executable, "-c", "import sys; print(sys.argv[1:]); sys.exit(len(sys.argv) - 1)"]


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    confine.commands(ws, {"judge": "judge", "board": None})
    return ws


def test_the_run_answers_a_command_with_its_output_and_exit_code(tmp_path):
    ws = _ws(tmp_path)
    stop = confine.serve(ws, ECHO, {})
    try:
        r = subprocess.run(["./judge", "a note; rm -rf x", "$(id)"], cwd=ws, capture_output=True, text=True, timeout=30)
        assert r.returncode == 3 and r.stdout == "['judge', 'a note; rm -rf x', '$(id)']\n"     # words, never a shell line
        assert subprocess.run(["./board", "read"], cwd=ws, capture_output=True, text=True, timeout=30).stdout == "['read']\n"
    finally:
        stop.set()
    assert not list((ws / confine.ASKED).iterdir()) and not list((ws / confine.ANSWERED).iterdir())


def test_nothing_is_read_or_run_through_a_link(tmp_path):
    ws, secret = _ws(tmp_path), tmp_path / "secret"
    secret.write_text("post\0held-out\0")
    (ws / confine.ASKED / "1").symlink_to(secret)                    # a request that is a link to a file outside
    assert confine.answer(ws, ECHO, {}) == 0 and not list((ws / confine.ANSWERED).iterdir())
    (ws / confine.ASKED / "1").unlink()
    (ws / "program.py").symlink_to(secret)                           # the program a link to a file outside
    (ws / confine.ASKED / "2").write_bytes(b"judge\0")
    assert confine.answer(ws, ECHO, {}, ("program.py",)) == 1
    assert "is a link" in (ws / confine.ANSWERED / "2").read_text() and (ws / confine.ANSWERED / "2.code").read_text() == "2"
    (ws / confine.ASKED).rmdir()
    (ws / confine.ASKED).symlink_to(tmp_path)                        # the requests' directory a link outside
    assert confine.answer(ws, ECHO, {}) == 0 and secret.exists()


def test_a_file_tool_is_refused_a_path_outside_the_agents_directory(tmp_path):
    ws, lib, secret = _ws(tmp_path), tmp_path / "python", tmp_path / "secret"
    lib.mkdir()
    secret.write_text("x")
    (ws / "link").symlink_to(secret)
    hook = confine.guard([ws, lib], [ws])

    def refused(tool, **given):
        out = asyncio.run(hook({"tool_name": tool, "tool_input": given, "cwd": str(ws)}))
        return out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"
    assert not refused("Read", file_path="program.py") and not refused("Read", file_path=str(lib / "a.py"))
    assert not refused("Grep", pattern="x") and not refused("Write", file_path=str(ws / "new.py"))
    assert refused("Read", file_path=str(secret)) and refused("Read", file_path="../secret")
    assert refused("Read", file_path="link") and refused("Grep", pattern="x", path=str(tmp_path))
    assert refused("Edit", file_path=str(lib / "a.py")) and refused("Write", file_path="link")


def test_the_sessions_options_sandbox_the_shell_unless_the_jail_is_waived(tmp_path, monkeypatch):
    pytest.importorskip("claude_agent_sdk")
    ws = _ws(tmp_path)
    monkeypatch.setenv("LAB_NO_JAIL", "1")
    assert confine.options(ws, [tmp_path / "repo"]) == {}
    monkeypatch.delenv("LAB_NO_JAIL")
    o = confine.options(ws, [tmp_path / "repo"])
    box = o["sandbox"]
    assert box["enabled"] and box["failIfUnavailable"] and not box["allowUnsandboxedCommands"]
    assert str((tmp_path / "repo").resolve()) in box["filesystem"]["denyRead"] and str(Path.home()) in box["filesystem"]["denyRead"]
    assert str(ws) in box["filesystem"]["allowRead"] and box["filesystem"]["allowWrite"] == [str(ws)]
    assert box["network"]["allowedDomains"] == [] and box["network"]["strictAllowlist"]
    assert "Glob" not in o["tools"] and o["hooks"]["PreToolUse"][0].on_failure == "block"
