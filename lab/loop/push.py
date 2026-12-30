"""A win on the engine repo: the patch kept in the ledger, its branch pushed, a pull request labelled perf opened."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from lab.loop.types import Candidate, Pushed
from whetstone.records import ledger

LABEL = "perf"
API = "https://api.github.com"


def sh(argv: list[str], cwd: Path, stdin: str | None = None) -> str:
    return subprocess.run(argv, cwd=cwd, input=stdin, text=True, capture_output=True, check=True).stdout.strip()


def github(method: str, path: str, data: dict) -> dict:
    """One GitHub API call with GH_TOKEN; its JSON reply."""
    req = urllib.request.Request(f"{API}{path}", json.dumps(data).encode(), method=method,
                                 headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}",
                                          "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"{}")


def slug(url: str) -> str:
    """`owner/name` of a GitHub remote URL."""
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?/?$", url)
    if not m:
        raise ValueError(f"not a GitHub remote: {url}")
    return m.group(1)


def push(c: Candidate, body: str, repo: Path, branch: str, onto: str, root: Path = ledger.ROOT, sh=sh,
         api=github) -> Pushed:
    """`c.patch` committed on `branch` from `onto` in a worktree of `repo`, pushed, and a PR into `onto` opened."""
    blob = ledger.put_blob(c.patch.encode(), root, ".patch")
    with tempfile.TemporaryDirectory() as d:
        tree = Path(d) / "tree"
        sh(["git", "worktree", "add", "-b", branch, str(tree), onto], repo)
        try:
            sh(["git", "apply", "--index", "-"], tree, c.patch)
            sh(["git", "commit", "-m", c.note], tree)
            sh(["git", "push", "-u", "origin", branch], tree)
        finally:
            sh(["git", "worktree", "remove", "--force", str(tree)], repo)
    name = slug(sh(["git", "remote", "get-url", "origin"], repo))
    pr = api("POST", f"/repos/{name}/pulls", {"title": c.note, "head": branch, "base": onto, "body": body})
    api("POST", f"/repos/{name}/issues/{pr['number']}/labels", {"labels": [LABEL]})
    return Pushed(branch, pr["html_url"], blob)
